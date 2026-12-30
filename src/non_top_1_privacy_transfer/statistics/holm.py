"""Within-family correction retaining all preregistered hypotheses."""
from non_top_1_privacy_transfer_metrics import holm


def adjust(p_values):
    """Map names to adjusted values. Keep missing tests in the multiplicity count."""
    names = list(p_values)
    if not names:
        raise ValueError("A prespecified family cannot be empty")
    adjusted = holm([1. if p_values[k] is None else p_values[k] for k in names])
    return {k: None if p_values[k] is None else float(v)
            for k, v in zip(names, adjusted)}
