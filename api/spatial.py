"""
Global and local Moran's I on grid zones, in numpy (the same definitions as esda, used for the paper):

  weights   queen contiguity of the 1 km cells; a cell without neighbours gets its 2 nearest zones (symmetric),
            row-standardised
  global    I = z'Wz / z'z, E[I] = -1/(n-1), pseudo p-value from random permutations of the values
  local     I_i = (n-1) z_i (Wz)_i / z'z, conditional permutations (the other values are shuffled around zone i),
            cluster HH / LH / LL / HL when p_i < alpha, otherwise "ns"
Pseudo p-values are folded as in esda: (min(#{sim >= obs}, #{sim < obs}) + 1) / (permutations + 1).
"""
import numpy as np

QUADRANT = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}


def queen_neighbours(cells: list[tuple[int, int]], centroids: list[tuple[float, float]], fallback: int = 2) -> list[list[int]]:
    index = {c: i for i, c in enumerate(cells)}
    nb = []
    for cx, cy in cells:
        nb.append([index[(cx + dx, cy + dy)] for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                   if (dx or dy) and (cx + dx, cy + dy) in index])
    pts = np.asarray(centroids, dtype=float)
    for i in range(len(cells)):
        if nb[i] or len(cells) < 2:
            continue
        d = ((pts - pts[i]) ** 2).sum(axis=1)
        d[i] = np.inf
        for j in np.argsort(d)[:fallback]:
            j = int(j)
            nb[i].append(j)
            if i not in nb[j]:
                nb[j].append(i)
    return nb


def _lag(nb: list[list[int]], z: np.ndarray) -> np.ndarray:
    return np.array([z[n].mean() if n else 0.0 for n in nb])


def _fold(sims: np.ndarray, obs: float) -> float:
    larger = int((sims >= obs).sum())
    if len(sims) - larger < larger:
        larger = len(sims) - larger
    return (larger + 1) / (len(sims) + 1)


def moran(y, nb: list[list[int]], permutations: int = 999, alpha: float = 0.05, seed: int = 42) -> dict:
    y = np.asarray(y, dtype=float)
    n = len(y)
    rng = np.random.default_rng(seed)
    z = y - y.mean()
    den = float(z @ z)
    if n < 3 or den == 0:
        raise ValueError("Moran's I needs at least 3 zones with different values")
    lag = _lag(nb, z)
    I = float(z @ lag / den)
    sims = np.array([(lambda p: float(p @ _lag(nb, p) / den))(rng.permutation(z)) for _ in range(permutations)])
    # local
    zs = z / y.std()
    den_l = float(zs @ zs)
    lag_s = _lag(nb, zs)
    Is = (n - 1) * zs * lag_s / den_l
    local = []
    for i in range(n):
        k = len(nb[i])
        others = np.delete(zs, i)
        if k == 0:
            p_i = 1.0
        else:
            draws = np.array([rng.choice(others, size=k, replace=False).mean() for _ in range(permutations)])
            p_i = _fold((n - 1) * zs[i] * draws / den_l, float(Is[i]))
        q = 1 if zs[i] > 0 and lag_s[i] > 0 else 2 if zs[i] <= 0 and lag_s[i] > 0 else 3 if zs[i] <= 0 else 4
        local.append({"local_I": float(Is[i]), "p_sim": p_i, "quadrant": QUADRANT[q],
                      "cluster": QUADRANT[q] if p_i < alpha else "ns"})
    return {"n_zones": n, "avg_neighbors": float(np.mean([len(x) for x in nb])), "I": I, "EI": -1 / (n - 1),
            "p_sim": _fold(sims, I), "permutations": permutations, "local": local}
