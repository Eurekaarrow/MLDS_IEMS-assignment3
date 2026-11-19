"""Part 1.1 (1): class distribution of the whole dataset and of 5 users.

Label convention (LEAF FEMNIST): 0-9 digits, 10-35 uppercase A-Z, 36-61 lowercase a-z.
  python data_stats.py
"""
import os
import string

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "data")
os.makedirs(OUT, exist_ok=True)
NAMES = list(string.digits + string.ascii_uppercase + string.ascii_lowercase)

d = np.load(os.path.join(HERE, "data", "femnist.npz"))
ys = [d[f"y{i}"] for i in range(100)]
sizes = np.array([len(y) for y in ys])
Y = np.concatenate(ys)
cnt = np.bincount(Y, minlength=62)
test_cnt = np.bincount(d["y_test"], minlength=62)

print(f"clients: 100, samples: {len(Y)} train+val, {len(d['y_test'])} test")
print(f"samples per client: min {sizes.min()}, median {int(np.median(sizes))}, max {sizes.max()}")
print(f"digits {cnt[:10].sum()/len(Y)*100:.1f}%, uppercase {cnt[10:36].sum()/len(Y)*100:.1f}%, lowercase {cnt[36:].sum()/len(Y)*100:.1f}%")
top = np.argsort(-cnt)[:5]
print("most frequent classes:", ", ".join(f"'{NAMES[c]}' {cnt[c]/len(Y)*100:.1f}%" for c in top))
print("least frequent classes:", ", ".join(f"'{NAMES[c]}' {cnt[c]}" for c in np.argsort(cnt)[:5]))
ncls = np.array([len(np.unique(y)) for y in ys])
print(f"distinct classes per client: min {ncls.min()}, median {int(np.median(ncls))}, max {ncls.max()}")
# total-variation distance between each client's label distribution and the global one
glob = cnt / cnt.sum()
tv = np.array([0.5 * np.abs(np.bincount(y, minlength=62) / len(y) - glob).sum() for y in ys])
print(f"TV distance client vs global label distribution: min {tv.min():.3f}, median {np.median(tv):.3f}, max {tv.max():.3f}")

# 5 users: smallest, largest, median size, and the most / least typical label distributions
users = []
for order in (np.argsort(sizes), np.argsort(-sizes), np.argsort(sizes)[50:], np.argsort(tv), np.argsort(-tv)):
    users.append(int(next(u for u in order if u not in users)))  # 5 distinct users
why = ["fewest samples", "most samples", "median size", "most typical labels", "least typical labels"]
for u, w in zip(users, why):
    c = np.bincount(ys[u], minlength=62)
    print(f"user {u:2d} ({w}): n={sizes[u]}, {int((c > 0).sum())} classes, digits {c[:10].sum()/sizes[u]*100:.0f}%, "
          f"top: " + ", ".join(f"'{NAMES[k]}'x{c[k]}" for k in np.argsort(-c)[:3]) + f", TV={tv[u]:.3f}")

fig, axs = plt.subplots(2, 1, figsize=(14, 7))
x = np.arange(62)
axs[0].bar(x - 0.2, cnt / cnt.sum(), 0.4, label="train+val (100 clients)", color="#3182ce")
axs[0].bar(x + 0.2, test_cnt / test_cnt.sum(), 0.4, label="test", color="#ed8936")
axs[0].set_xticks(x, NAMES, fontsize=7); axs[0].set_ylabel("Fraction of samples"); axs[0].legend(frameon=False)
axs[0].set_title("Class distribution of the whole dataset")
for u, w in zip(users, why):
    axs[1].plot(x, np.bincount(ys[u], minlength=62) / sizes[u], marker="o", ms=3, lw=1, label=f"user {u} ({w}, n={sizes[u]})")
axs[1].set_xticks(x, NAMES, fontsize=7); axs[1].set_ylabel("Fraction of the user's samples"); axs[1].legend(frameon=False, fontsize=8)
axs[1].set_title("Class distribution of 5 users")
for ax in axs:
    ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "class_distribution.png"), dpi=150); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [3, 1]})
H = np.stack([np.bincount(y, minlength=62) / len(y) for y in ys])
im = axs[0].imshow(H.T, aspect="auto", cmap="magma_r")
axs[0].set_yticks([0, 10, 36], ["0 (digits)", "A", "a"]); axs[0].set_xlabel("Client id"); axs[0].set_ylabel("Class")
axs[0].set_title("Label distribution of every client"); plt.colorbar(im, ax=axs[0], label="fraction")
axs[1].hist(sizes, bins=20, color="#38a169"); axs[1].set_xlabel("Samples per client"); axs[1].set_ylabel("Clients")
axs[1].set_title("Client sizes")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "clients_overview.png"), dpi=150); plt.close(fig)
print("plots in", OUT)
