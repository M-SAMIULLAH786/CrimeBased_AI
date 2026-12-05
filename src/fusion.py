from dataclasses import dataclass


RECOMMENDATIONS = {
    "fire": "Follow the authorized fire-response protocol and request human verification.",
    "smoke": "Request an authorized on-site safety check; do not infer a fire from a sensor score alone.",
    "road_collision": "Notify the authorized response team for human assessment.",
    "person_fall": "Request a welfare check through the configured authorized protocol.",
    "physical_altercation": "Request trained human review; no automated enforcement action.",
    "equipment_fault": "Notify maintenance to inspect the affected safety equipment.",
    "emergency": "Follow the configured emergency protocol; verified events are not suppressed by low historical risk.",
    "historical_advisory": "Review existing area safety measures; this is an area-level advisory, not a prediction about a person.",
}

CRITICAL = {"fire", "emergency", "road_collision"}


@dataclass(frozen=True)
class FusionDecision:
    create_alert: bool
    priority: str
    recommendation: str
    reason: str


def evaluate_signal(*, category: str, source: str, confidence: float | None, verified: bool) -> FusionDecision:
    normalized = category.strip().lower()
    if verified:
        return FusionDecision(
            True,
            "critical" if normalized in CRITICAL or source == "emergency_report" else "high",
            RECOMMENDATIONS.get(normalized, "A verified event requires human-led review and the configured response protocol."),
            "Verified events are not suppressed or downgraded by historical risk estimates.",
        )
    if source == "historical_advisory":
        return FusionDecision(
            True,
            "advisory",
            RECOMMENDATIONS["historical_advisory"],
            "Historical area-level estimate only; it is not a real-time event confirmation.",
        )
    priority = "high" if normalized in CRITICAL and source == "sensor" else "review"
    recommendation = RECOMMENDATIONS.get(
        normalized, "Request human verification before taking any action."
    )
    confidence_note = "confidence supplied" if confidence is not None else "confidence unavailable"
    return FusionDecision(
        True,
        priority,
        recommendation,
        f"Unverified signal from {source}; {confidence_note}. Human verification is required.",
    )
