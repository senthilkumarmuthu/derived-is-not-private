# Sanity test: with strong, persistent per-user tastes, history must beat popularity.
import numpy as np
from gcv import measure
rng = np.random.default_rng(0)
n, C = 1500, 40
pop = rng.dirichlet(np.ones(C))
taste = rng.lognormal(0, 1.5, (n, C)) * pop
taste /= taste.sum(1, keepdims=True)
def draw(m): return np.array([np.bincount(rng.choice(C, m, p=t), minlength=C) for t in taste])
H = draw(30); Y = (draw(8) > 0).astype(int)
for name, X in [("none", np.zeros((n, 0))), ("history", H.astype(float))]:
    u = measure.utility(X, Y, 0)
    print(name, {m: round(float(np.nanmean(u[m]['ndcg'])), 3) for m in u})
