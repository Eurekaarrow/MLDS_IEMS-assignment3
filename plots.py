"""Figures for the report.

  python plots.py part1 --final final_C0.1     # curves of the chosen config + C/E comparison + drift plot
  python plots.py ray   --run ray_4clients
  python plots.py part2 --prefix noise_         # noise sweep (accuracy vs b) + curves + gallery
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "results", "runs")
FIG = os.path.join(HERE, "results", "figures")
os.makedirs(FIG, exist_ok=True)


def load(run):
    with open(os.path.join(RUNS, run + ".json")) as f:
        return json.load(f)


def xy(pairs):
    a = np.array(pairs)
    return a[:, 0], a[:, 1]


def curves(h, title, fname, keys=("loss", "acc")):
    fig, axs = plt.subplots(1, len(keys), figsize=(6.2 * len(keys), 3.8))
    axs = np.atleast_1d(axs)
    for ax, k in zip(axs, keys):
        for split, col in (("train", "#3182ce"), ("val", "#dd6b20")):
            ax.plot(*xy(h[f"{split}_{k}"]), color=col, lw=1.6, label=f"{'training' if split == 'train' else 'validation'} {k}")
        ax.set_xlabel("Communication round"); ax.set_ylabel("Accuracy" if k == "acc" else "Cross-entropy loss")
        ax.grid(alpha=0.3); ax.legend(frameon=False)
    extra = f" | test acc {h['test_acc']:.3f}" if h.get("test_acc") is not None else ""
    fig.suptitle(title + extra); fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=150); plt.close(fig)


def part1(final):
    h = load(final)
    curves(h, "FedAvg, C = 10%, chosen hyper-parameters (aggregated over all clients)", "part1_final_curves.png")
    # C x E comparison (lr 0.05, 500 rounds, 2 seeds)
    Cs, Es = [0.02, 0.05, 0.1], [1, 5, 10, 20]
    T, V = np.full((3, 4), np.nan), np.full((3, 4), np.nan)
    for i, C in enumerate(Cs):
        for j, E in enumerate(Es):
            rs = [load(os.path.basename(f)[:-5]) for f in glob.glob(os.path.join(RUNS, f"grid_C{C}_E{E}_s*.json"))]
            if rs:
                T[i, j] = np.mean([r["train_acc"][-1][1] for r in rs]); V[i, j] = np.mean([r["val_acc"][-1][1] for r in rs])
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    w = 0.13
    for i, C in enumerate(Cs):
        axs[0].bar(np.arange(4) + (i - 1) * 2 * w - w / 2, T[i], w, label=f"train, C={C:.0%}", alpha=0.55)
        axs[0].bar(np.arange(4) + (i - 1) * 2 * w + w / 2, V[i], w, label=f"val, C={C:.0%}")
    axs[0].set_xticks(range(4), [f"E={e}" for e in Es]); axs[0].set_ylim(0.6, 0.9); axs[0].set_ylabel("Final accuracy (round 500)")
    axs[0].legend(frameon=False, fontsize=7, ncol=3); axs[0].set_title("Final training / validation accuracy by C and E")
    for E, col in zip(Es, ["#a0aec0", "#3182ce", "#dd6b20", "#38a169"]):
        r = load(f"grid_C0.1_E{E}_s0")
        axs[1].plot(*xy(r["val_acc"]), color=col, label=f"E={E}")
    axs[1].set_title("Validation accuracy vs round, C = 10%"); axs[1].set_xlabel("Communication round"); axs[1].set_ylabel("Validation accuracy")
    axs[1].legend(frameon=False); axs[1].set_ylim(0, 0.85)
    for C, col in zip(Cs, ["#a0aec0", "#3182ce", "#dd6b20"]):
        r = load(f"grid_C{C}_E5_s0")
        axs[2].plot(*xy(r["val_acc"]), color=col, label=f"C={C:.0%} ({max(1, round(C * 100))} clients)")
    axs[2].set_title("Validation accuracy vs round, E = 5"); axs[2].set_xlabel("Communication round")
    axs[2].legend(frameon=False); axs[2].set_ylim(0, 0.85)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "part1_C_E_comparison.png"), dpi=150); plt.close(fig)
    np.savetxt(os.path.join(FIG, "part1_grid_val.txt"), V, fmt="%.4f", header="rows C=0.02,0.05,0.1; cols E=1,5,10,20")
    np.savetxt(os.path.join(FIG, "part1_grid_train.txt"), T, fmt="%.4f", header="rows C=0.02,0.05,0.1; cols E=1,5,10,20")
    drift()
    fairness(final)


def fairness(final):
    """Non-standard plot: accuracy of the single global model on each client's own validation data,
    against the client's size and how atypical its label distribution is."""
    import fl
    clients, _ = fl.load_data(0)
    w = torch.load(os.path.join(RUNS, final + "_weights.pt"))
    h = load(final)
    times = np.bincount(np.concatenate(h["selected"]), minlength=100)
    glob_c = np.bincount(np.concatenate([c[1] for c in clients] + [c[3] for c in clients]), minlength=62); glob_c = glob_c / glob_c.sum()
    acc, n, tv = [], [], []
    for x, y, xv, yv in clients:
        acc.append(fl.evaluate(w, xv, yv)[1]); n.append(len(y) + len(yv))
        tv.append(0.5 * np.abs(np.bincount(np.concatenate([y, yv]), minlength=62) / (len(y) + len(yv)) - glob_c).sum())
    acc, n, tv = map(np.array, (acc, n, tv))
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    sc = axs[0].scatter(n, acc, c=tv, cmap="plasma", s=25); plt.colorbar(sc, ax=axs[0], label="TV distance to global label dist.")
    axs[0].set_xlabel("Samples on the client"); axs[0].set_ylabel("Global model accuracy on the client's validation data")
    axs[1].scatter(tv, acc, c="#3182ce", s=20); axs[1].set_xlabel("TV distance of client labels to global"); axs[1].set_ylabel("Client validation accuracy")
    axs[2].scatter(times, acc, c="#dd6b20", s=20); axs[2].set_xlabel("Times the client was selected in 500 rounds"); axs[2].set_ylabel("Client validation accuracy")
    for ax in axs:
        ax.grid(alpha=0.3)
    r = lambda a, b: np.corrcoef(a, b)[0, 1]
    fig.suptitle(f"Per-client accuracy of the global model: corr with size {r(n, acc):+.2f}, with label skew {r(tv, acc):+.2f}, "
                 f"with participation {r(times, acc):+.2f}; worst client {acc.min():.2f}, best {acc.max():.2f}")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "nonstandard_client_fairness.png"), dpi=150); plt.close(fig)
    print(f"fairness: client val acc min {acc.min():.3f} median {np.median(acc):.3f} max {acc.max():.3f}; "
          f"corr size {r(n, acc):+.2f}, skew {r(tv, acc):+.2f}, participation {r(times, acc):+.2f}; "
          f"selected per client min {times.min()} max {times.max()} (expected {500*10/100:.0f})")


def drift():
    """Non-standard plot: how much do the selected clients agree with the aggregated update?
    cos(Δ_k, Δ_global) per client per round, for different local epochs E."""
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    for E, col in zip([1, 5, 10, 20], ["#a0aec0", "#3182ce", "#dd6b20", "#38a169"]):
        r = load(f"grid_C0.1_E{E}_s0")
        c = np.array(r["update_cos"])  # rounds x clients
        m = c.mean(1)
        k = 10
        axs[0].plot(np.convolve(m, np.ones(k) / k, mode="valid"), color=col, label=f"E={E}")
        axs[1].hist(c[100:].ravel(), bins=50, alpha=0.5, color=col, density=True, label=f"E={E}: mean {c[100:].mean():.2f}")
    axs[0].set_xlabel("Communication round"); axs[0].set_ylabel("mean cos(client update, aggregated update)")
    axs[0].set_title("Client drift: agreement of local updates with the FedAvg update")
    axs[1].set_xlabel("cos(client update, aggregated update), rounds 100-500"); axs[1].set_ylabel("density")
    axs[1].set_title("Distribution over clients and rounds")
    for ax in axs:
        ax.grid(alpha=0.3); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "nonstandard_client_drift.png"), dpi=150); plt.close(fig)


def ray_plot(run):
    h = load(run)
    curves(h, "Ray actors, 4 clients per round (aggregated over all clients)", "part1_ray_curves.png")
    pids = h["pids"]
    print(f"ray: {len(pids)} rounds, {len({p for r in pids for p in r})} distinct actor processes, "
          f"{np.mean(np.diff([0] + h['time'])):.2f} s per round, test acc {h['test_acc']}")


def part2(prefix, chosen):
    files = sorted(glob.glob(os.path.join(RUNS, prefix + "b*_s*.json")))
    by_b = {}
    for f in files:
        b = float(re.search(r"_b([0-9.]+)_s", f).group(1))
        r = load(os.path.basename(f)[:-5])
        by_b.setdefault(b, []).append(r)
    bs = sorted(by_b)
    tr = np.array([[r["train_acc"][-1][1] for r in by_b[b]] for b in bs])
    trc = np.array([[r["train_clean_acc"][-1][1] for r in by_b[b]] for b in bs])
    te = np.array([[r["test_acc"] for r in by_b[b]] for b in bs])
    va = np.array([[r["val_acc"][-1][1] for r in by_b[b]] for b in bs])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for arr, lab, col, mk in ((tr, "final training accuracy (on the perturbed training data)", "#3182ce", "o"),
                              (te, "test accuracy (clean held-out test data)", "#dd6b20", "s"),
                              (trc, "training accuracy on the clean training images", "#a0aec0", "^")):
        ax.errorbar(bs, arr.mean(1), yerr=arr.std(1), marker=mk, capsize=3, color=col, label=lab)
    ax.set_xscale("symlog", linthresh=0.05); ax.set_xlabel("Laplace noise scale b (pixel range is [0, 1])")
    ax.set_ylabel("Accuracy"); ax.set_title("FedAvg with Laplace-perturbed local data (C = 10%)")
    ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "part2_accuracy_vs_b.png"), dpi=150); plt.close(fig)
    with open(os.path.join(FIG, "part2_table.txt"), "w") as f:
        f.write("b  train(perturbed)  train(clean)  val  test   [mean over seeds]\n")
        for i, b in enumerate(bs):
            f.write(f"{b:<5} {tr[i].mean():.4f} {trc[i].mean():.4f} {va[i].mean():.4f} {te[i].mean():.4f}\n")
    print(open(os.path.join(FIG, "part2_table.txt")).read())
    h = by_b[chosen][0]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(*xy(h["train_acc"]), label="training accuracy (perturbed data)", color="#3182ce")
    ax.plot(*xy(h["val_acc"]), label="validation accuracy", color="#dd6b20")
    ax.set_xlabel("Communication round"); ax.set_ylabel("Accuracy"); ax.grid(alpha=0.3); ax.legend(frameon=False)
    ax.set_title(f"FedAvg with Laplace noise b = {chosen}, C = 10% | test acc {h['test_acc']:.3f}")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "part2_curves_chosen_b.png"), dpi=150); plt.close(fig)
    # non-standard: what a client actually trains on, and how the first layer reacts to the noise
    import fl
    clients, _ = fl.load_data(0)
    x = clients[3][0][:1]
    show = [b for b in bs if b in (0, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0)] or bs[:7]
    fig, axs = plt.subplots(2, len(show), figsize=(2.1 * len(show), 5.0))
    rng = np.random.default_rng(0)
    for j, b in enumerate(show):
        xn = x + fl.laplace_noise(x.shape, b, rng)
        axs[0, j].imshow(xn.reshape(28, 28), cmap="gray", vmin=-0.5, vmax=1.5); axs[0, j].set_title(f"b = {b}"); axs[0, j].axis("off")
        f0 = next(f for f in files if float(re.search(r"_b([0-9.]+)_s", f).group(1)) == b and f.endswith("_s0.json"))
        W = torch.load(f0[:-5] + "_weights.pt")[0]
        axs[1, j].imshow(W[:16].abs().mean(0).reshape(28, 28).numpy(), cmap="viridis"); axs[1, j].axis("off")
        axs[1, j].text(0.5, -0.08, f"‖W1‖ = {W.norm():.1f}", transform=axs[1, j].transAxes, ha="center", va="top", fontsize=9)
    axs[0, 0].set_ylabel("perturbed image"); axs[1, 0].set_ylabel("first-layer |weights|")
    fig.suptitle("What a client trains on (top) and the mean |first-layer weight| per pixel after training (bottom)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "nonstandard_noise_gallery.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["part1", "ray", "part2"])
    p.add_argument("--final", default="final_C0.1")
    p.add_argument("--run", default="ray_4clients")
    p.add_argument("--prefix", default="noise_")
    p.add_argument("--chosen", type=float, default=0.3)
    a = p.parse_args()
    {"part1": lambda: part1(a.final), "ray": lambda: ray_plot(a.run), "part2": lambda: part2(a.prefix, a.chosen)}[a.what]()
    print("figures in", FIG)
