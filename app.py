"""Gradio app: movie recommendations from the from-scratch biased matrix factorization."""
import io
import os
import urllib.request
import zipfile

import numpy as np
import gradio as gr

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
if not os.path.exists("data/ml-100k/u.item"):
    print("Downloading MovieLens 100k (5 MB) ...")
    os.makedirs("data", exist_ok=True)
    zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read())).extractall("data")

titles = {}
for line in open("data/ml-100k/u.item", encoding="latin-1"):
    p = line.split("|")
    titles[int(p[0]) - 1] = p[1]
d = np.load("results/model.npz")
mu, bu, bi, P, Q = float(d["mu"]), d["bu"], d["bi"], d["P"], d["Q"]
train = np.load("results/split.npz")["train"]
counts = np.bincount(train[:, 0].astype(int), minlength=len(bu))


def recommend(user_id, n):
    u = int(user_id) - 1
    if not 0 <= u < len(bu):
        raise gr.Error(f"User id must be 1..{len(bu)}")
    mine = train[train[:, 0] == u]
    rated = set(mine[:, 1].astype(int))
    loved = mine[mine[:, 2].argsort()[::-1]][:10]
    scores = np.clip(mu + bu[u] + bi + P[u] @ Q.T, 1, 5)
    recs = [i for i in scores.argsort()[::-1] if i not in rated][:int(n)]
    return ([[titles[int(i)], float(r)] for i, r in loved[:, 1:]] if len(loved) else [],
            [[titles[int(i)], round(float(scores[i]), 2)] for i in recs],
            f"User {int(user_id)} has {len(mine)} ratings in the training set.")


with gr.Blocks(title="MovieLens recommender") as demo:
    gr.Markdown("# MovieLens recommender (biased matrix factorization from scratch)\n"
                "Pick a user from the MovieLens 100k dataset to see what they rated highest and what the model recommends. "
                "Test RMSE 0.935.")
    with gr.Row():
        uid = gr.Number(value=int(np.argsort(counts)[-50]) + 1, precision=0, label=f"User id (1-{len(bu)})")
        n = gr.Slider(5, 30, value=10, step=1, label="How many recommendations")
        btn = gr.Button("Recommend", variant="primary")
    info = gr.Markdown()
    with gr.Row():
        loved = gr.Dataframe(headers=["Highest rated by user", "rating"], label="Loved")
        recs = gr.Dataframe(headers=["Recommended", "predicted rating"], label="Recommended")
    btn.click(recommend, [uid, n], [loved, recs, info])
    demo.load(recommend, [uid, n], [loved, recs, info])

if __name__ == "__main__":
    demo.launch()
