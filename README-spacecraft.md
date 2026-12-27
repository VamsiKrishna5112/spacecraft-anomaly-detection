# Spacecraft Anomaly Detection

Flags anomalous segments in spacecraft telemetry, following the
forecast-then-threshold approach of NASA's telemanom system (SMAP / Mars
Science Laboratory channels): predict the next value, score the error,
and alert only on sustained error.

## Method
- Seasonal profile learned from the clean head of the channel is subtracted, leaving residuals.
- Residuals are smoothed over a 15-point window; an adaptive
  threshold (median + 4 sigma) separates normal drift from anomalies.
- Segments shorter than 10 points are discarded as noise spikes.
- Output: anomaly segments + precision / recall / F1 against labels.

## Data
`data/labeled_anomalies.csv` is the real NASA SMAP/MSL label file from the
telemanom repository (82 channels, expert-labelled anomaly sequences).
The demo channel is synthetic telemetry in SMAP format with labelled
anomaly segments at the same indices as SMAP channel P-1, so the pipeline
can be evaluated end to end; `detect()` runs unchanged on a real
channel `.npy` array.

## Run
```bash
python detector.py
pytest -q
```
