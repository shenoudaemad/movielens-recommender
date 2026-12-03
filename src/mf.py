"""Biased matrix factorization trained with SGD, written from scratch."""
import numpy as np


class BiasedMF:
    def __init__(self, n_users, n_items, k=32, lr=0.005, reg=0.02, seed=42):
        rng = np.random.default_rng(seed)
        self.k, self.lr, self.reg = k, lr, reg
        self.mu = 0.0
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_items)
        self.P = rng.normal(0, 0.1, (n_users, k))
        self.Q = rng.normal(0, 0.1, (n_items, k))

    def predict_one(self, u, i):
        return self.mu + self.bu[u] + self.bi[i] + self.P[u] @ self.Q[i]

    def predict_all(self, pairs):
        u, i = pairs[:, 0].astype(int), pairs[:, 1].astype(int)
        return self.mu + self.bu[u] + self.bi[i] + (self.P[u] * self.Q[i]).sum(axis=1)

    def fit_epoch(self, ratings, rng):
        """One shuffled SGD pass over (user, item, rating) rows."""
        order = rng.permutation(len(ratings))
        sq = 0.0
        for idx in order:
            u, i = int(ratings[idx, 0]), int(ratings[idx, 1])
            r = ratings[idx, 2]
            err = r - self.predict_one(u, i)
            sq += err * err
            self.bu[u] += self.lr * (err - self.reg * self.bu[u])
            self.bi[i] += self.lr * (err - self.reg * self.bi[i])
            pu = self.P[u].copy()
            self.P[u] += self.lr * (err * self.Q[i] - self.reg * self.P[u])
            self.Q[i] += self.lr * (err * pu - self.reg * self.Q[i])
        return np.sqrt(sq / len(ratings))
