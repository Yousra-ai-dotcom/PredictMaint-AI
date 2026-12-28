"""Synthetic test fixtures ONLY — no scientific value."""
import argparse
from pathlib import Path
import numpy as np

def generate(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    for split, count in (("train", 16), ("test", 6)):
        rows, labels = [], []
        for i in range(1, count+1):
            life = int(rng.integers(35, 70))
            remaining = 0 if split == "train" else int(rng.integers(5, 20))
            labels.append(remaining)
            for c in range(1, life-remaining+1):
                sensor = 10 + np.arange(21) + (c/life)*np.linspace(-2, 3, 21) + rng.normal(0,.15,21)
                rows.append([i,c,0.,0.,100.,*sensor])
        np.savetxt(out/f"{split}_FD001.txt", rows, fmt="%.6f")
        if split == "test":
            np.savetxt(out/"RUL_FD001.txt", labels, fmt="%d")
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/demo")
    generate(p.parse_args().out)
