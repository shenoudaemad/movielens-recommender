"""Train biased MF on MovieLens 100k; write history per epoch (resumable)."""
import json
import os
import time

import numpy as np

from src.mf import BiasedMF

EPOCHS = int(os.environ.get("EPOCHS", 15))
K = int(os.environ.get("K", 32))

os.makedirs("results", exist_ok=True)
raw = np.loadtxt("data/ml-100k/u.data", dtype=int, usecols=(0, 1, 2))  # user, item, rating
u = raw[:, 0] - 1
i = raw[:, 1] - 1
r = raw[:, 2].astype(float)
n_users, n_items = u.max() + 1, i.max() + 1

rng = np.random.default_rng(0)
perm = rng.permutation(len(raw))
n_test = 20000
test_idx, train_idx = perm[:n_test], perm[n_test:]
train = np.stack([u[train_idx], i[train_idx], r[train_idx]], axis=1)
test = np.stack([u[test_idx], i[test_idx], r[test_idx]], axis=1)

# baselines
mu = train[:, 2].mean()
base_rmse = float(np.sqrt(((test[:, 2] - mu) ** 2).mean()))
user_mean = np.full(n_users, mu)
item_mean = np.full(n_items, mu)
for uu in range(n_users):
    m = train[:, 0] == uu
    if m.any():
        user_mean[uu] = train[m, 2].mean()
for ii in range(n_items):
    m = train[:, 1] == ii
    if m.any():
        item_mean[ii] = train[m, 2].mean()
bi_pred = np.clip((user_mean[test[:, 0].astype(int)] + item_mean[test[:, 1].astype(int)]) / 2, 1, 5)
ui_rmse = float(np.sqrt(((test[:, 2] - bi_pred) ** 2).mean()))
print(f"baselines: global-mean RMSE={base_rmse:.4f}, user/item-mean RMSE={ui_rmse:.4f}", flush=True)

model = BiasedMF(n_users, n_items, k=K)
model.mu = mu
hist_path = "results/history.jsonl"
open(hist_path, "w").close()
for epoch in range(EPOCHS):
    t0 = time.time()
    tr = model.fit_epoch(train, rng)
    pred = np.clip(model.predict_all(test), 1, 5)
    te = float(np.sqrt(((test[:, 2] - pred) ** 2).mean()))
    mae = float(np.abs(test[:, 2] - pred).mean())
    with open(hist_path, "a") as f:
        f.write(json.dumps({"epoch": epoch + 1, "train_rmse": round(float(tr), 4),
                            "test_rmse": round(te, 4), "test_mae": round(mae, 4),
                            "seconds": round(time.time() - t0, 1)}) + "\n")
    print(f"epoch {epoch + 1}/{EPOCHS} train_rmse={tr:.4f} test_rmse={te:.4f} mae={mae:.4f} ({time.time() - t0:.0f}s)", flush=True)
    np.savez("results/model.npz", bu=model.bu, bi=model.bi, P=model.P, Q=model.Q, mu=model.mu)
with open("results/split.npz", "wb") as f:
    np.savez(f, train=train, test=test)
with open("results/baselines.json", "w") as f:
    json.dump({"global_mean_rmse": round(base_rmse, 4), "user_item_mean_rmse": round(ui_rmse, 4),
               "n_train": len(train), "n_test": len(test), "k": K}, f, indent=2)
print("done", flush=True)
