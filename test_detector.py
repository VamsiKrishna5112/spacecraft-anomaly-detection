import numpy as np
from detector import detect, evaluate, make_demo_telemetry, segments
def test_detects_anomalies():
    x, truth = make_demo_telemetry()
    mask, _ = detect(x)
    assert evaluate(mask, truth)["f1"] > 0.7
def test_clean_signal_no_segments():
    t = np.arange(4000)
    x = 0.5 + 0.25 * np.sin(2 * np.pi * t / 500)
    mask, _ = detect(x)
    assert segments(mask) == []
def test_segments_format():
    m = np.array([0,1,1,0,1], dtype=bool)
    assert segments(m) == [(1,2),(4,4)]
