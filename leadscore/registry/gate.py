"""The promotion gate and the per-tenant rule: pure functions, so every rule is easy to unit-test.

A challenger replaces the champion only if, on the *same* validation leads:
1. it improves the business metric (capture@20%) by at least a set margin, and
2. its probabilities don't get meaningfully worse (Brier score may rise by at most a
   tolerance), because sales staff read the scores as probabilities.
The margin stops the model from flip-flopping between versions on noise.

Both rules are applied to validation leads. The test leads are only reported, so their numbers
stay an honest estimate however many challengers are judged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

# Float tolerance: 0.41 - 0.40 is 0.00999... in floating point, which must still count as 0.01.
_EPS = 1e-9


@dataclass
class GateDecision:
    accepted: bool
    reasons: list[str]
    metric: str
    champion_value: float | None
    challenger_value: float

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_promotion(
    champion: dict | None,
    challenger: dict,
    metric: str = "capture_at_20",
    min_improvement: float = 0.005,
    max_brier_increase: float = 0.005,
) -> GateDecision:
    challenger_value = float(challenger[metric])
    if champion is None:
        return GateDecision(
            True,
            ["No current champion: the first model is promoted."],
            metric,
            None,
            challenger_value,
        )

    champion_value = float(champion[metric])
    reasons: list[str] = []
    accepted = True

    gain = challenger_value - champion_value
    if gain < min_improvement - _EPS:
        accepted = False
        reasons.append(
            f"{metric} changed by {gain:+.4f} ({champion_value:.4f} -> {challenger_value:.4f}); "
            f"at least {min_improvement:+.4f} is required."
        )
    else:
        reasons.append(
            f"{metric} improved by {gain:+.4f} ({champion_value:.4f} -> {challenger_value:.4f})."
        )

    brier_change = float(challenger["brier"]) - float(champion["brier"])
    if brier_change > max_brier_increase + _EPS:
        accepted = False
        reasons.append(
            f"Brier score worsened by {brier_change:+.4f}; "
            f"at most {max_brier_increase:+.4f} is allowed."
        )
    else:
        reasons.append(f"Brier score changed by {brier_change:+.4f} (within tolerance).")

    return GateDecision(accepted, reasons, metric, champion_value, challenger_value)


def tenant_model_wins(gain: float, interval_low: float, min_gain: float) -> bool:
    """Phase 2: does a tenant's own model replace the global model for that tenant?

    Only if, on the tenant's validation leads, its gain over the global model is more than the
    margin AND the lower end of the gain's 90% bootstrap interval is above zero. At a few
    hundred leads a gain of 0.005 is less than one conversion, so the margin alone can't tell a
    real gain from noise; the interval can.
    """
    return gain > min_gain and interval_low > 0
