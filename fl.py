"""FedAvg on Federated EMNIST (100 clients, 62 classes) with optional Laplace input perturbation.

  python fl.py --C 0.1 --E 5 --rounds 300 --run base            # sequential FedAvg
  python fl.py --C 0.04 --E 5 --rounds 300 --ray --run ray4      # clients as Ray actors (4 per round)
  python fl.py --C 0.1 --E 5 --b 0.5 --run noise_b0.5            # Laplace noise of scale b on local training images
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "femnist.npz")
RESULTS = os.path.join(HERE, "results")


def load_data(seed=0, iid=False):
    """Returns per-client (x_train, y_train, x_val, y_val) and the test set. Images are flattened and
    inverted (ink = 1, background = 0). Each client's data is split 80/20 with its own shuffle."""
    d = np.load(DATA)
    rng = np.random.default_rng(seed)
    xs = [1.0 - d[f"x{i}"].reshape(-1, 784) for i in range(100)]
    ys = [d[f"y{i}"] for i in range(100)]
    if iid:  # validation only: pool all clients and deal the samples out at random, same client sizes
        X, Y = np.concatenate(xs), np.concatenate(ys)
        perm = rng.permutation(len(Y)); sizes = [len(y) for y in ys]
        cuts = np.cumsum(sizes)[:-1]
        xs = np.split(X[perm], cuts); ys = np.split(Y[perm], cuts)
    clients = []
    for x, y in zip(xs, ys):
        p = rng.permutation(len(y))
        n_tr = int(round(0.8 * len(y)))
        clients.append((x[p[:n_tr]], y[p[:n_tr]], x[p[n_tr:]], y[p[n_tr:]]))
    return clients, (1.0 - d["x_test"].reshape(-1, 784), d["y_test"])


def laplace_noise(shape, b, rng):
    return rng.laplace(0.0, b, size=shape).astype(np.float32) if b > 0 else np.zeros(shape, np.float32)


class MLP(nn.Module):
    """2-layer fully connected net: 784 -> 128 (ReLU) -> 62."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 62)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def get_weights(model):
    return [p.detach().cpu().clone() for p in model.state_dict().values()]


def set_weights(model, weights):
    model.load_state_dict({k: w for k, w in zip(model.state_dict().keys(), weights)})


def local_train(weights, x, y, E, B, lr, seed, device="cpu", clip=0.0):
    """Client update: E epochs of minibatch SGD from the global weights on local data only.
    B <= 0 means full batch (one gradient step per epoch). Returns new weights and the mean loss."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = MLP().to(device)
    set_weights(model, weights)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    X, Y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    n = len(Y); bs = n if B <= 0 else min(B, n)
    losses = []
    for _ in range(E):
        perm = torch.randperm(n, generator=g).to(device) if B > 0 else torch.arange(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(X[idx]), Y[idx])
            opt.zero_grad(); loss.backward()
            if clip > 0:  # gradient-norm clipping (needed for very noisy inputs, see report)
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            losses.append(loss.item())
    return get_weights(model), float(np.mean(losses))


def fedavg(updates, sizes, weighted=True):
    """Server aggregation: w = sum_k n_k w_k / sum_k n_k (weighted=False is only used in a test)."""
    a = np.asarray(sizes, np.float64)
    a = a / a.sum() if weighted else np.full(len(sizes), 1.0 / len(sizes))
    return [sum(float(ak) * w[j] for ak, w in zip(a, updates)) for j in range(len(updates[0]))]


@torch.no_grad()
def evaluate(weights, X, Y, device="cpu"):
    model = MLP().to(device); set_weights(model, weights)
    out = model(torch.from_numpy(X).to(device))
    y = torch.from_numpy(Y).to(device)
    return F.cross_entropy(out, y).item(), (out.argmax(1) == y).float().mean().item()


def make_ray_actor():
    import ray

    @ray.remote
    class ClientActor:
        """One actor per selected client per round. It only ever receives that client's own data."""
        def __init__(self, cid, x, y, device):
            self.cid, self.x, self.y, self.device = cid, x, y, device

        def train(self, weights, E, B, lr, seed, clip=0.0):
            w, loss = local_train(weights, self.x, self.y, E, B, lr, seed, self.device, clip)
            return self.cid, w, loss, len(self.y), os.getpid()
    return ClientActor


def run(a, clients=None, test=None, verbose=True):
    """Runs FedAvg and returns the history dict. Train / val metrics are aggregated over all 100 clients
    (pooled, i.e. weighted by sample count). The test set is only touched once, after the last round."""
    if clients is None:
        clients, test = load_data(a.data_seed, iid=a.iid)
    K = len(clients)
    m = int(np.clip(round(a.C * K), 1, K))  # at least one client per round, never more than K
    rng = np.random.default_rng(a.seed)
    nrng = np.random.default_rng(a.seed + 999)
    # Laplace mechanism: each client perturbs its own training images once, before training
    train_x = [c[0] + laplace_noise(c[0].shape, a.b, nrng) for c in clients]
    torch.manual_seed(a.seed)
    weights = get_weights(MLP())
    Xtr = np.concatenate(train_x); Ytr = np.concatenate([c[1] for c in clients])
    Xva = np.concatenate([c[2] for c in clients]); Yva = np.concatenate([c[3] for c in clients])
    Xtr_clean = np.concatenate([c[0] for c in clients])
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "train_clean_acc", "selected",
                            "client_loss", "update_cos", "pids", "time", "dropped"]}
    if a.ray:
        import ray
        if not ray.is_initialized():
            ray.init(num_cpus=a.ray_cpus, num_gpus=a.ray_gpus, include_dashboard=False, log_to_driver=False)
        Actor = make_ray_actor()
        gpu_share = (a.ray_gpus / m) if a.ray_gpus > 0 else 0  # split the GPU(s) between the m actors
        dev = "cuda" if a.ray_gpus > 0 else "cpu"
    t0 = time.time()
    for r in range(1, a.rounds + 1):
        sel = np.sort(rng.choice(K, m, replace=False))
        seeds = [int(a.seed * 100000 + r * 100 + k) for k in sel]
        if a.ray:
            actors = [Actor.options(num_cpus=1, num_gpus=min(gpu_share, 1)).remote(int(k), train_x[k], clients[k][1], dev)
                      for k in sel]
            res = ray.get([act.train.remote(weights, a.E, a.B, a.lr, s, a.clip) for act, s in zip(actors, seeds)])
            for act in actors:  # actors only live for the round they were selected in
                ray.kill(act)
            res = sorted(res)
            ups, losses, sizes, pids = [x[1] for x in res], [x[2] for x in res], [x[3] for x in res], [x[4] for x in res]
        else:
            out = [local_train(weights, train_x[k], clients[k][1], a.E, a.B, a.lr, s, clip=a.clip) for k, s in zip(sel, seeds)]
            ups, losses, sizes, pids = [o[0] for o in out], [o[1] for o in out], [len(clients[k][1]) for k in sel], []
        # a diverged client (NaN / inf weights) must not poison the global model: drop its update
        ok = [all(torch.isfinite(w).all() for w in u) for u in ups]
        hist["dropped"].append(int(len(ok) - sum(ok)))
        if not any(ok):
            hist["selected"].append(sel.tolist()); hist["client_loss"].append(losses); hist["update_cos"].append([])
            hist["pids"].append(pids); hist["time"].append(time.time() - t0)
            continue
        ups = [u for u, k in zip(ups, ok) if k]; sizes = [n for n, k in zip(sizes, ok) if k]
        new = fedavg(ups, sizes)
        # client drift diagnostic: cosine between each client's update and the aggregated update
        flat = lambda ws: torch.cat([w.flatten() for w in ws])
        g = flat(new) - flat(weights)
        cos = [F.cosine_similarity(flat(u) - flat(weights), g, dim=0).item() for u in ups]
        weights = new
        if r % a.eval_every == 0 or r == a.rounds or r <= 10:
            tl, ta = evaluate(weights, Xtr, Ytr); vl, va = evaluate(weights, Xva, Yva)
            hist["train_loss"].append((r, tl)); hist["train_acc"].append((r, ta))
            hist["val_loss"].append((r, vl)); hist["val_acc"].append((r, va))
            hist["train_clean_acc"].append((r, evaluate(weights, Xtr_clean, Ytr)[1]))
            if verbose and (r % 50 == 0 or r == a.rounds):
                print(f"[{a.run}] round {r:4d} train acc {ta:.3f} val acc {va:.3f} val loss {vl:.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        hist["selected"].append(sel.tolist()); hist["client_loss"].append(losses)
        hist["update_cos"].append(cos); hist["pids"].append(pids); hist["time"].append(time.time() - t0)
    hist["test_loss"] = hist["test_acc"] = None
    if a.test:  # only for the final, already chosen configuration (never used for model selection)
        hist["test_loss"], hist["test_acc"] = evaluate(weights, *test)
    hist["config"] = vars(a).copy()
    if verbose:
        msg = f"TEST accuracy {hist['test_acc']:.4f}" if a.test else f"final val acc {hist['val_acc'][-1][1]:.4f}"
        print(f"[{a.run}] {msg}  (m={m} clients/round, {time.time() - t0:.0f}s)")
    if a.run:
        os.makedirs(os.path.join(RESULTS, "runs"), exist_ok=True)
        with open(os.path.join(RESULTS, "runs", a.run + ".json"), "w") as f:
            json.dump(hist, f)
        torch.save(weights, os.path.join(RESULTS, "runs", a.run + "_weights.pt"))
    return hist, weights


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--C", type=float, default=0.1, help="fraction of clients per round")
    p.add_argument("--E", type=int, default=5, help="local epochs")
    p.add_argument("--B", type=int, default=20, help="local batch size (<=0: full batch)")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--rounds", type=int, default=300)
    p.add_argument("--b", type=float, default=0.0, help="Laplace noise scale on training pixels")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_seed", type=int, default=0)
    p.add_argument("--iid", action="store_true", help="re-partition the data IID (validation test only)")
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--ray", action="store_true")
    p.add_argument("--ray_cpus", type=int, default=4)
    p.add_argument("--ray_gpus", type=float, default=0)
    p.add_argument("--clip", type=float, default=0.0, help="local gradient-norm clipping (0 = off)")
    p.add_argument("--test", action="store_true", help="evaluate on the held-out test set at the end")
    p.add_argument("--run", default="")
    return p


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(parser().parse_args())
