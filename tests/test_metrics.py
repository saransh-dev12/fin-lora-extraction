import math

import pytest

from fin_lora.metrics import compute_metrics, cost_per_1k, latency_summary


def test_perfect_predictions():
    y = ["negative", "neutral", "positive", "positive"]
    m = compute_metrics(y, y)
    assert m["n"] == 4
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["weighted_f1"] == 1.0
    assert m["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 2]]
    assert m["per_class"]["positive"]["support"] == 2


def test_known_imperfect_predictions():
    y_true = ["negative", "negative", "neutral", "positive"]
    y_pred = ["negative", "neutral", "neutral", "positive"]
    m = compute_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["per_class"]["negative"]["precision"] == pytest.approx(1.0)
    assert m["per_class"]["negative"]["recall"] == pytest.approx(0.5)
    assert m["per_class"]["negative"]["f1"] == pytest.approx(2 / 3)
    assert m["per_class"]["neutral"]["precision"] == pytest.approx(0.5)
    assert m["per_class"]["neutral"]["recall"] == pytest.approx(1.0)
    assert m["per_class"]["neutral"]["f1"] == pytest.approx(2 / 3)
    assert m["per_class"]["positive"]["f1"] == pytest.approx(1.0)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1.0) / 3)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_metrics_validation():
    with pytest.raises(ValueError, match="same length"):
        compute_metrics(["negative"], [])
    with pytest.raises(ValueError, match="empty"):
        compute_metrics([], [])
    with pytest.raises(ValueError, match="Unknown labels"):
        compute_metrics(["negative"], ["bullish"])


def test_latency_summary():
    summary = latency_summary([10.0, 20.0, 30.0, 40.0])
    assert summary["mean_ms_per_sample"] == pytest.approx(25.0)
    assert summary["n"] == 4
    assert summary["total_s"] == pytest.approx(0.1)
    assert summary["p50_ms_per_sample"] == pytest.approx(25.0)
    assert 30.0 <= summary["p95_ms_per_sample"] <= 40.0
    with pytest.raises(ValueError, match="No latency"):
        latency_summary([])


def test_cost_per_1k():
    # 3600 ms/sample = 1 hour for 1000 samples at $2/hour -> $2
    assert cost_per_1k(3600.0, 2.0) == pytest.approx(2.0)
    assert cost_per_1k(10.0, 0.0) == 0.0
    assert math.isclose(cost_per_1k(10.0, 0.5), 1000 * 0.01 / 3600 * 0.5, rel_tol=1e-12)
    with pytest.raises(ValueError):
        cost_per_1k(-1.0, 1.0)
