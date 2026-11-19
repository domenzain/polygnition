"""Named scalar latency candidates shared by the generator and fitter."""

LEGACY_STRATEGIES = {
    "horner": ("horner", 0),
    **{f"dorn{k}": ("dorn", k) for k in (2, 4, 5, 6)},
}
STRATEGIES = {
    **LEGACY_STRATEGIES,
    "estrin": ("estrin", 0),
    **{f"dorn{k}": ("dorn", k) for k in (8, 12, 16)},
}
