# MovieLens Recommender (matrix factorization from scratch)

A movie recommender built on biased matrix factorization trained with SGD,
implemented from scratch in NumPy — global mean, per-user and per-item biases,
and 32-dimensional latent factors, all hand-coded. Trained on MovieLens 100k
(80k train / 20k test).

## Results

| Model | Test RMSE | Test MAE |
|---|---|---|
| Global-mean baseline | 1.1218 | — |
| User/item-mean baseline | 0.9780 | — |
| **Biased MF (k=32, 15 epochs)** | **0.9347** | **0.7382** |

Training takes ~15 seconds on CPU total.

![RMSE curve](results/rmse_curve.png)
![predicted vs actual](results/pred_vs_actual.png)

### Sample recommendations

For user 387 (246 ratings; loves Fargo, The Shining, Twelve Monkeys, Paths of
Glory), the model's top-10 unseen picks are in
[results/sample_recommendations.json](results/sample_recommendations.json) —
e.g. dark/acclaimed titles matching that taste profile.

## Usage

```bash
pip install -r requirements.txt
# download MovieLens 100k and extract to data/ml-100k
curl -L -o ml-100k.zip https://files.grouplens.org/datasets/movielens/ml-100k.zip
python -c "import zipfile; zipfile.ZipFile('ml-100k.zip').extractall('data')"
python train.py       # SGD training, per-epoch metrics to results/history.jsonl
python recommend.py   # plots + sample top-10 recommendations
```

## Layout

- `src/mf.py` — BiasedMF: prediction and one shuffled SGD epoch
- `train.py` — data split, baselines, training loop, checkpointing
- `recommend.py` — RMSE/prediction plots, top-N recommendations with titles

## License

MIT — see [LICENSE](LICENSE).
