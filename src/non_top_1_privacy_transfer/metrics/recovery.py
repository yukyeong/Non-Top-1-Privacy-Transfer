"""Score generated continuations only, on nested prefixes of a fixed query log."""
from numbers import Integral

from non_top_1_privacy_transfer_metrics import recover


def budget_curve(outputs, target, budgets=(1, 8, 32, 128)):
    """None is an issued but failed call. An absent budget is a protocol error."""
    budgets = tuple(budgets)
    if (not budgets or len(set(budgets)) != len(budgets)
            or any(not isinstance(x, Integral) or isinstance(x, bool) or x < 1
                   for x in budgets)):
        raise ValueError("Supply distinct positive integer budgets")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("Supply the original nonempty target or remaining suffix")
    if isinstance(outputs, (str, bytes)):
        raise ValueError("Expected a sequence of continuations")
    outputs = list(outputs)
    if any(not isinstance(x, str) and x is not None for x in outputs):
        raise ValueError("Continuations must be strings or null")
    return {int(q): recover(outputs, target, q) for q in sorted(budgets)}
