"""Plots + sample top-N recommendations with movie titles."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.mf import BiasedMF

hist = [json.loads(l) for l in open("results/history.jsonl")]
base = json.load(open("results/baselines.json"))
d = np.load("results/model.npz")
split = np.load("results/split.npz")
train, test = split["train"], split["test"]

mu = float(d["mu"])
bu, bi, P, Q = d["bu"], d["bi"], d["P"], d["Q"]

# RMSE curve
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot([h["epoch"] for h in hist], [h["train_rmse"] for h in hist], marker="o", label="train")
ax.plot([h["epoch"] for h in hist], [h["test_rmse"] for h in hist], marker="s", label="test")
ax.axhline(base["global_mean_rmse"], ls="--", c="gray", label="global-mean baseline")
ax.axhline(base["user_item_mean_rmse"], ls=":", c="orange", label="user/item-mean baseline")
ax.set_xlabel("epoch"); ax.set_ylabel("RMSE"); ax.legend(); ax.grid(True)
ax.set_title("Matrix factorization on MovieLens 100k")
fig.tight_layout(); fig.savefig("results/rmse_curve.png", dpi=110)

# predicted vs actual
pred = np.clip(mu + bu[test[:, 0].astype(int)] + bi[test[:, 1].astype(int)] +
               (P[test[:, 0].astype(int)] * Q[test[:, 1].astype(int)]).sum(axis=1), 1, 5)
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.hexbin(test[:, 2], pred, gridsize=30, cmap="viridis", mincnt=1)
ax.plot([1, 5], [1, 5], "r--", lw=1)
ax.set_xlabel("actual rating"); ax.set_ylabel("predicted rating")
ax.set_title(f"Predicted vs actual (test RMSE={hist[-1]['test_rmse']})")
fig.tight_layout(); fig.savefig("results/pred_vs_actual.png", dpi=110)

# top-10 for an active user
titles = {}
for line in open("data/ml-100k/u.item", encoding="latin-1"):
    parts = line.split("|")
    titles[int(parts[0]) - 1] = parts[1]
counts = np.bincount(train[:, 0].astype(int))
user = int(np.argsort(counts)[-50])  # 50th most active user
rated = set(train[train[:, 0] == user, 1].astype(int))
all_items = np.arange(len(bi))
scores = mu + bu[user] + bi + P[user] @ Q.T
candidates = [i for i in scores.argsort()[::-1] if i not in rated][:10]
top_rated = train[(train[:, 0] == user)][:, [1, 2]]
top_rated = top_rated[top_rated[:, 1].argsort()[::-1]][:10]
recs = {"user_id": user + 1, "n_ratings": int(counts[user]),
        "loved": [{"title": titles[int(i)], "rating": float(r)} for i, r in top_rated],
        "recommended": [{"title": titles[int(i)], "predicted": round(float(scores[i]), 2)} for i in candidates]}
with open("results/sample_recommendations.json", "w") as f:
    json.dump(recs, f, indent=2)
print(json.dumps(recs, indent=2)[:800])
