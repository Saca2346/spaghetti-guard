"""Ubah hasil Isaac Sim menjadi format simulasi lama (train/val/calib/test2k.npz dan seq_*.npy).

  python ke_format_latih.py hasil keluaran
"""
import glob, io, os, sys
import numpy as np
from PIL import Image


def buka(f):
    d = np.load(f); b = d["byte"].tobytes(); u = np.r_[0, np.cumsum(d["panjang"].astype(np.int64))]
    X = np.stack([np.asarray(Image.open(io.BytesIO(b[i:j])).convert("RGB")) for i, j in zip(u[:-1], u[1:])])
    return X, d


asal, tuju = sys.argv[1:3]; os.makedirs(tuju, exist_ok=True)
for n in ("train", "val", "calib", "test2k"):
    H = [buka(f) for f in sorted(glob.glob(f"{asal}/{n}_*.npz"))]
    X, y, s = np.concatenate([h[0] for h in H]), np.concatenate([h[1]["y"] for h in H]), np.concatenate([h[1]["s"] for h in H])
    i = np.random.default_rng(0).permutation(len(X)); np.savez_compressed(f"{tuju}/{n}.npz", X=X[i], y=y[i], s=s[i]); print(n, X.shape, np.bincount(y))
for j in ("normal", "fail"):
    for t in ("dev", "eval"):
        S = np.stack([buka(f)[0] for f in sorted(glob.glob(f"{asal}/seq_{j}_{t}_*.npz"))]); np.save(f"{tuju}/seq_{j}_{t}.npy", S); print("seq", j, t, S.shape)
