"""The promotion gate (business-metric margin plus calibration tolerance) and the rule for a
tenant's own model (margin plus a bootstrap interval above zero)."""

from __future__ import annotations

from leadscore.registry.gate import evaluate_promotion, tenant_model_wins


def metrics(capture: float, brier: float) -> dict:
    return {"capture_at_20": capture, "brier": brier, "roc_auc": 0.8}


def test_first_model_is_accepted_when_there_is_no_champion():
    decision = evaluate_promotion(None, metrics(0.40, 0.17))
    assert decision.accepted


def test_clear_improvement_with_similar_calibration_is_accepted():
    decision = evaluate_promotion(metrics(0.40, 0.170), metrics(0.42, 0.168))
    assert decision.accepted
    assert any("capture_at_20" in r for r in decision.reasons)


def test_improvement_below_the_margin_is_rejected():
    decision = evaluate_promotion(metrics(0.400, 0.170), metrics(0.403, 0.165))
    assert not decision.accepted


def test_worse_challenger_is_rejected():
    assert not evaluate_promotion(metrics(0.42, 0.17), metrics(0.38, 0.17)).accepted


def test_better_ranking_with_much_worse_calibration_is_rejected():
    decision = evaluate_promotion(metrics(0.40, 0.170), metrics(0.45, 0.180))
    assert not decision.accepted
    assert any("Brier" in r for r in decision.reasons)


def test_exact_margin_is_accepted_despite_floating_point_error():
    # 0.41 - 0.40 is 0.009999... in floating point.
    decision = evaluate_promotion(
        metrics(0.40, 0.17), metrics(0.41, 0.17), min_improvement=0.01, max_brier_increase=0.0
    )
    assert decision.accepted


# --- Phase 2: a tenant's own model vs the global model ------------------------------------------
def test_tenant_model_needs_its_whole_interval_above_zero():
    # Better by more than the margin, but the interval includes zero: could be noise.
    assert not tenant_model_wins(gain=0.02, interval_low=-0.01, min_gain=0.005)
    # Better by more than the margin, and the whole interval is above zero.
    assert tenant_model_wins(gain=0.02, interval_low=0.004, min_gain=0.005)


def test_tenant_model_also_needs_more_than_the_margin():
    # A gain that is real but tiny isn't worth a separate model to train and monitor.
    assert not tenant_model_wins(gain=0.004, interval_low=0.001, min_gain=0.005)
    assert not tenant_model_wins(gain=0.005, interval_low=0.001, min_gain=0.005)
