"""Spacecraft telemetry anomaly detection (NASA SMAP/MSL style).

Removes the channel's seasonal pattern, then flags sustained residuals
above an adaptive threshold as anomaly segments -- the forecast-then-
threshold idea behind NASA's telemanom system, in lightweight NumPy.
Works on real SMAP/MSL .npy channels; demo data is synthetic telemetry
in the same format with labelled anomaly segments.
"""
import numpy as np

def seasonal_residual(x, period=500, train=2000):
    """Subtract the average seasonal profile learned from the clean head."""
    profile = np.array([x[i:train:period].mean() for i in range(period)])
    return x - profile[np.arange(len(x)) % period]

def detect(x, period=500, k=5.0, min_len=10):
    resid = seasonal_residual(x, period)
    smooth = np.convolve(np.abs(resid), np.ones(15) / 15, mode="same")
    base = smooth[:2000]
    thresh = max(np.median(base) + k * np.std(base), 0.08)
    mask = smooth > thresh
    out = np.zeros_like(mask); i = 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]: j += 1
            if j - i >= min_len: out[i:j] = True
            i = j
        else: i += 1
    return out, smooth

def segments(mask):
    segs, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]: j += 1
            segs.append((i, j - 1)); i = j
        else: i += 1
    return segs

def evaluate(mask, truth):
    tp = int((mask & truth).sum()); fp = int((mask & ~truth).sum()); fn = int((~mask & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}

def make_demo_telemetry(n=8000, seed=7):
    rng = np.random.default_rng(seed); t = np.arange(n)
    x = 0.5 + 0.25 * np.sin(2 * np.pi * t / 500) + rng.normal(0, 0.03, n)
    truth = np.zeros(n, dtype=bool)
    for start, end, shift in [(2149, 2349, 0.45), (4536, 4844, -0.4), (6500, 6750, 0.5)]:
        x[start:end] += shift; truth[start:end] = True
    return x, truth

if __name__ == "__main__":
    x, truth = make_demo_telemetry()
    mask, _ = detect(x)
    print("detected segments:", segments(mask))
    print("true segments:    ", segments(truth))
    print("metrics:", evaluate(mask, truth))
