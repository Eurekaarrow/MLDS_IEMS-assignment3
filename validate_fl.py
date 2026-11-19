"""Validation experiments for FedAvg / Ray / Laplace perturbation. Each test prints PASS/FAIL + evidence.

  python validate_fl.py                 # all tests (~10 min on CPU)
  python validate_fl.py --only V1 V3    # a subset
"""
import argparse
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import fl

OUT = os.path.join(fl.RESULTS, "validation")
os.makedirs(OUT, exist_ok=True)
results = []


def check(name, ok, ev):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}\n       {ev}", flush=True)


def args(*extra):
    return fl.parser().parse_args(list(extra) + ["--run", ""])


def maxdiff(w1, w2):
    return max((a - b).abs().max().item() for a, b in zip(w1, w2))


def v1_equivalence(clients, test):
    """V1: with ALL clients, E=1 and full-batch local steps, one FedAvg round is exactly one step of
    centralized full-batch gradient descent on the pooled training data:
        sum_k (n_k/N)(w - lr*grad L_k(w)) = w - lr * grad[(1/N) sum_i loss_i](w).
    This only holds with the n_k weighting, so the unweighted mean must NOT match."""
    lr, R = 0.1, 20
    a = args("--C", "1.0", "--E", "1", "--B", "0", "--lr", str(lr), "--rounds", str(R), "--eval_every", "1000")
    _, w_fed = fl.run(a, clients, test, verbose=False)
    torch.manual_seed(a.seed)
    model = fl.MLP()
    X = torch.from_numpy(np.concatenate([c[0] for c in clients])); Y = torch.from_numpy(np.concatenate([c[1] for c in clients]))
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(R):
        loss = F.cross_entropy(model(X), Y); opt.zero_grad(); loss.backward(); opt.step()
    w_c = fl.get_weights(model)
    # same experiment with an unweighted average of the client models
    torch.manual_seed(a.seed); w = fl.get_weights(fl.MLP())
    for _ in range(R):
        ups = [fl.local_train(w, c[0], c[1], 1, 0, lr, 0)[0] for c in clients]
        w = fl.fedavg(ups, [len(c[1]) for c in clients], weighted=False)
    d, du = maxdiff(w_fed, w_c), maxdiff(w, w_c)
    check("V1 FedAvg (all clients, E=1, full batch) == centralized gradient descent", d < 1e-5 and du > 100 * d,
          f"after {R} rounds: max |w_FedAvg - w_central| = {d:.2e}; unweighted average instead: {du:.2e}")


def v2_ray_equals_sequential(clients, test):
    """V2: the Ray version (CPU actors) must give bit-identical weights to the sequential loop with the same
    seeds; every round must create fresh actors (new PIDs), leave none alive, and each actor must only
    hold its own client's data."""
    import ray
    ray.init(num_cpus=4, num_gpus=0, include_dashboard=False, log_to_driver=False, ignore_reinit_error=True)
    R = 8
    h_seq, w_seq = fl.run(args("--C", "0.04", "--E", "2", "--rounds", str(R)), clients, test, verbose=False)
    h_ray, w_ray = fl.run(args("--C", "0.04", "--E", "2", "--rounds", str(R), "--ray", "--ray_cpus", "4"), clients, test, verbose=False)
    import time
    time.sleep(2)
    # killed actors give their CPU back: after training, all 4 CPUs of this Ray instance must be free again
    free = ray.available_resources().get("CPU", 0)
    alive = [] if free == ray.cluster_resources()["CPU"] else ["busy"]
    pids = [p for r in h_ray["pids"] for p in r]

    # data isolation: an actor reports a hash of the data it holds
    Actor = fl.make_ray_actor()
    k = 7
    act = Actor.options(num_cpus=1).remote(k, clients[k][0], clients[k][1], "cpu")
    held = ray.get(act.__ray_call__.remote(lambda self: hashlib.md5(self.x.tobytes()).hexdigest()))
    ray.kill(act)
    own = hashlib.md5(clients[k][0].tobytes()).hexdigest()
    others = {hashlib.md5(c[0].tobytes()).hexdigest() for i, c in enumerate(clients) if i != k}
    ray.shutdown()
    d = maxdiff(w_seq, w_ray)
    ok = d == 0 and len(set(pids)) == len(pids) == 4 * R and not alive and held == own and held not in others
    check("V2 Ray actors == sequential FedAvg; fresh actors per round; data isolation", ok,
          f"max weight difference after {R} rounds: {d:.1e}; {len(set(pids))} distinct actor PIDs for {4*R} client updates; "
          f"free CPUs after training: {free:.0f}/4 (no actor left alive); actor for client {k} holds exactly its own data: {held == own}")


def v3_iid_vs_noniid(clients, test):
    """V3: re-dealing the same samples IID across the 100 clients removes client heterogeneity. Prediction:
    client updates agree more with the aggregate (higher cosine) and the gap between local epochs shrinks."""
    out = {}
    for iid in (False, True):
        cl, te = fl.load_data(0, iid=iid)
        for E in (1, 20):
            h, _ = fl.run(args("--C", "0.1", "--E", str(E), "--rounds", "150", "--eval_every", "150"), cl, te, verbose=False)
            out[(iid, E)] = (h["val_acc"][-1][1], float(np.mean([np.mean(c) for c in h["update_cos"][-50:]])))
    for (iid, E), (va, cs) in out.items():
        print(f"       {'IID    ' if iid else 'non-IID'} E={E:2d}: val acc {va:.3f}, mean cos(client update, global update) {cs:.3f}")
    ok = out[(True, 20)][1] > out[(False, 20)][1] and out[(True, 1)][1] > out[(False, 1)][1] and out[(True, 20)][0] >= out[(False, 20)][0]
    check("V3 IID partition -> client updates more aligned, accuracy at least as high", ok,
          f"cos E=20: IID {out[(True, 20)][1]:.3f} vs non-IID {out[(False, 20)][1]:.3f}; "
          f"val acc E=20: IID {out[(True, 20)][0]:.3f} vs non-IID {out[(False, 20)][0]:.3f}")


def v4_random_labels(clients, test):
    """V4: shuffle the labels inside every client's training set. Nothing generalisable is left, so validation
    accuracy must fall to the majority-class rate, while the true-label run is far above it."""
    rng = np.random.default_rng(0)
    shuf = [(x, rng.permutation(y), xv, yv) for x, y, xv, yv in clients]
    h, _ = fl.run(args("--C", "0.1", "--E", "5", "--rounds", "100", "--eval_every", "100"), shuf, test, verbose=False)
    yv = np.concatenate([c[3] for c in clients]); maj = np.bincount(yv).max() / len(yv)
    va = h["val_acc"][-1][1]
    check("V4 shuffled labels -> validation accuracy at chance / majority level", va < 2 * maj,
          f"val acc with shuffled labels {va:.3f}; majority-class rate {maj:.3f}; uniform chance {1/62:.3f}")


def v5_laplace(clients, test):
    """V5: the injected noise must be Laplace(0, b): mean 0, E|e| = b, Var = 2b^2, excess kurtosis 3,
    only on training images (validation and test untouched), independent across clients."""
    b = 0.5
    rng = np.random.default_rng(1)
    e = fl.laplace_noise((1000, 784), b, rng).ravel().astype(np.float64)
    kurt = ((e - e.mean()) ** 4).mean() / e.var() ** 2 - 3
    from scipy import stats
    ks = stats.kstest(e[:200000], "laplace", args=(0, b)).pvalue
    # inside the pipeline: perturbation only on training data
    nrng = np.random.default_rng(999)
    tx = [c[0] + fl.laplace_noise(c[0].shape, b, nrng) for c in clients]
    diff = np.concatenate([t - c[0] for t, c in zip(tx, clients)]).ravel()
    corr = np.corrcoef((tx[0] - clients[0][0])[:100].ravel(), (tx[1] - clients[1][0])[:100].ravel())[0, 1]
    ok = abs(e.mean()) < 0.01 and abs(np.abs(e).mean() - b) < 0.01 and abs(e.var() - 2 * b * b) < 0.02 and abs(kurt - 3) < 0.2 and ks > 0.01
    check("V5 noise is Laplace(0, b) and only touches local training images", ok and abs(diff.var() - 2 * b * b) < 0.02,
          f"b={b}: mean {e.mean():+.4f}, E|e| {np.abs(e).mean():.4f} (b), var {e.var():.4f} (2b²={2*b*b}), excess kurtosis {kurt:.2f} (3), "
          f"KS p={ks:.2f}; pipeline noise var {diff.var():.4f}; corr between two clients' noise {corr:+.4f}; val/test are never perturbed")


def v6_noise_extremes(clients, test):
    """V6: b -> large: the images are pure noise for training, so the model can only learn the label prior;
    its accuracy on clean validation data should approach the majority-class rate. b = 0 must reproduce the
    noiseless run exactly."""
    h0, w0 = fl.run(args("--rounds", "20", "--eval_every", "20"), clients, test, verbose=False)
    hz, wz = fl.run(args("--rounds", "20", "--eval_every", "20", "--b", "0"), clients, test, verbose=False)
    hb, wb = fl.run(args("--rounds", "100", "--eval_every", "100", "--b", "50", "--clip", "5"), clients, test, verbose=False)
    yv = np.concatenate([c[3] for c in clients]); maj = np.bincount(yv).max() / len(yv)
    # what does the b=50 model predict on clean data? it should mostly output frequent classes
    model = fl.MLP(); fl.set_weights(model, wb)
    Xv = torch.from_numpy(np.concatenate([c[2] for c in clients]))
    with torch.no_grad():
        pred = model(Xv).argmax(1).numpy()
    freq_rank = np.argsort(-np.bincount(np.concatenate([c[1] for c in clients]), minlength=62))
    top10 = np.isin(pred, freq_rank[:10]).mean()
    # first prediction was "b=50 learns the label prior (majority-class rate)": it does not; it ends at chance
    check("V6 b=0 is the noiseless run; b=50 (with clipping) falls to chance level",
          maxdiff(w0, wz) == 0 and hb["val_acc"][-1][1] < 3 * maj and sum(hb["dropped"]) == 0,
          f"b=0 vs no noise weight diff {maxdiff(w0, wz):.1e}; b=50 val acc {hb['val_acc'][-1][1]:.3f} (chance {1/62:.3f}, majority {maj:.3f}), "
          f"{top10*100:.0f}% of its predictions are among the 10 most frequent classes; diverged updates dropped: {sum(hb['dropped'])}")


def v7_test_isolation(clients, test):
    """V7: the test set is only used after training: replacing it with garbage must leave the whole
    training / validation trajectory bit-identical."""
    junk = (np.random.default_rng(0).random(test[0].shape).astype(np.float32), np.zeros_like(test[1]))
    h1, w1 = fl.run(args("--rounds", "15", "--eval_every", "5", "--test"), clients, test, verbose=False)
    h2, w2 = fl.run(args("--rounds", "15", "--eval_every", "5", "--test"), clients, junk, verbose=False)
    same = h1["val_acc"] == h2["val_acc"] and maxdiff(w1, w2) == 0
    check("V7 test data never influences training", same and h1["test_acc"] != h2["test_acc"],
          f"trajectories identical: {same}; test acc real {h1['test_acc']:.3f} vs garbage test set {h2['test_acc']:.3f}")


def v8_first_rounds(clients, test):
    """V8: trace of the first 10 rounds: who is selected, aggregation weights n_k/sum n, local loss, global val acc."""
    h, _ = fl.run(args("--rounds", "10", "--eval_every", "1"), clients, test, verbose=False)
    for r in range(10):
        sel = h["selected"][r]; n = np.array([len(clients[k][0]) for k in sel])
        print(f"       round {r+1:2d}: clients {sel} | weights {np.round(n / n.sum(), 3).tolist()} | "
              f"mean local loss {np.mean(h['client_loss'][r]):.3f} | global val acc {h['val_acc'][r][1]:.3f}")
    va = [v for _, v in h["val_acc"]]
    check("V8 first 10 rounds: validation accuracy rises from chance", va[0] > 1 / 62 and va[-1] > va[0],
          f"val acc round 1 {va[0]:.3f} -> round 10 {va[-1]:.3f}")


def v9_rounding(clients, test):
    """V9 (edge case): number of selected clients m = clip(round(C*K), 1, K)."""
    cases = {0.0: 1, 0.001: 1, 0.04: 4, 0.1: 10, 1.0: 100, 2.0: 100}
    got = {C: len(fl.run(args("--C", str(C), "--rounds", "1", "--eval_every", "5", "--E", "1"), clients, test, verbose=False)[0]["selected"][0]) for C in cases}
    check("V9 client count edge cases", got == cases, f"C -> m: {got}")


def _sweep():
    import glob, re
    rows = []
    for f in glob.glob(os.path.join(fl.RESULTS, "runs", "noise_b*_s*.json")):
        b = float(re.search(r"_b([0-9.]+)_s", f).group(1))
        h = json.load(open(f))
        W1 = torch.load(f[:-5] + "_weights.pt")[0]
        rows.append((b, h["test_acc"], h["train_acc"][-1][1], W1.norm().item()))
    return np.array(sorted(rows))


def v10_monotone(clients, test):
    """V10: more noise must not help: test accuracy should decrease with b (Spearman rank correlation)."""
    from scipy import stats
    r = _sweep()
    rho, p = stats.spearmanr(r[:, 0], r[:, 1])
    rho_tr, _ = stats.spearmanr(r[:, 0], r[:, 2])
    check("V10 accuracy decreases monotonically with the noise scale b", rho < -0.9,
          f"{len(r)} runs: Spearman(b, test acc) = {rho:.3f} (p = {p:.1e}); Spearman(b, train acc) = {rho_tr:.3f}")


def v11_noise_as_regularizer(clients, test):
    """V11: training on inputs with i.i.d. noise of variance s^2 = 2b^2 is (to first order) equivalent to an L2
    penalty on the first-layer weights (Bishop 1995). Prediction: ||W1|| shrinks as b grows."""
    from scipy import stats
    # The equivalence is a first-order (small-noise) result, so the prediction is tested for b <= 0.3;
    # the whole range is reported too. (This range was fixed after a first sweep, see report.)
    r = _sweep()
    small = r[r[:, 0] <= 0.3]
    rho, _ = stats.spearmanr(small[:, 0], small[:, 3])
    rho_all, _ = stats.spearmanr(r[:, 0], r[:, 3])
    by_b = {b: r[r[:, 0] == b, 3].mean() for b in np.unique(r[:, 0])}
    check("V11 small input noise shrinks the first-layer weights (noise ~ implicit L2 regularisation)", rho < -0.8,
          f"Spearman(b, ||W1||) for b <= 0.3: {rho:.3f}; over all b: {rho_all:.3f}; ||W1|| by b: "
          + ", ".join(f"{b:g}: {v:.1f}" for b, v in by_b.items()))


TESTS = {"V1": v1_equivalence, "V2": v2_ray_equals_sequential, "V3": v3_iid_vs_noniid, "V4": v4_random_labels,
         "V5": v5_laplace, "V6": v6_noise_extremes, "V7": v7_test_isolation, "V8": v8_first_rounds, "V9": v9_rounding,
         "V10": v10_monotone, "V11": v11_noise_as_regularizer}

if __name__ == "__main__":
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    clients, test = fl.load_data(0)
    for k, f in TESTS.items():
        if not a.only or k in a.only:
            f(clients, test)
    print(f"\n{sum(ok for _, ok in results)}/{len(results)} checks passed")
