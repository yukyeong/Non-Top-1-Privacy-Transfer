"""Verify mass conservation, mixing bounds and counterexamples with exact fractions."""

from fractions import Fraction as F
from itertools import product
from typing import Sequence


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def l1(p, q):
    return sum(abs(x - y) for x, y in zip(p, q))


def winner(q):
    return q.index(max(q))


def mix(q: Sequence[F], band, strength, anchor=None):
    mass = sum(q[i] for i in band)
    anchor = anchor or (F(1, len(band)),) * len(band)
    out = list(q)
    for i, weight in zip(band, anchor):
        out[i] = (1 - strength) * q[i] + strength * mass * weight
    return tuple(out)


def examples():
    p = (F(1, 2), F(6, 25), F(4, 25), F(1, 10))
    q = (F(1, 2), F(1, 10), F(4, 25), F(6, 25))
    band = (1, 2, 3)
    print("strength    L1    TV    one-token success    vector success")
    for s in (F(0), F(1, 4), F(1, 2), F(3, 5), F(3, 4), F(1)):
        a, b = mix(p, band, s), mix(q, band, s)
        check(sum(a) == sum(b) == 1 and min(a + b) > 0, "probabilities")
        check(winner(a) == winner(b) == 0, "winner")
        distance = l1(a, b)
        check(distance == F(7, 25) * (1 - s), "equal mass contraction")
        best = sum(max(x, y) for x, y in zip(a, b)) / 2
        check(best == F(1, 2) + F(7, 100) * (1 - s), "single-token law")
        if s == F(3, 5):
            check(a == tuple(F(i, 250) for i in (125, 49, 41, 35)), "plus witness")
            check(b == tuple(F(i, 250) for i in (125, 35, 41, 49)), "minus witness")
        if s < 1:
            for out, original in ((a, p), (b, q)):
                mean = sum(out[1:]) / 3
                restored = tuple((v - s * mean) / (1 - s) for v in out[1:])
                check(restored == original[1:], "inverse")
            check(a[1] > a[3] and b[1] < b[3], "vector classifier")
        else:
            check(a == b == (F(1, 2),) + (F(1, 6),) * 3, "full replacement")
        print(s, distance, distance / 2, best, F(1) if a != b else F(1, 2), sep="    ")


def counterexamples():
    band = (0, 1)
    x = (F(3, 10), F(3, 10), F(4, 10))
    out = mix(x, band, F(1), (F(2, 3), F(1, 3)))
    check(winner(x) == 2 and out[0] == out[2] and winner(out) == 0, "tie")
    p = tuple(F(i, 100) for i in (34, 31, 35))
    q = tuple(F(i, 100) for i in (36, 29, 35))
    check(winner(p) not in band and winner(q) in band, "unequal gates")
    check(l1(p, q) == F(4, 100), "raw gap")
    check(l1(mix(p, band, F(1)), q) == F(7, 100), "gated gap")
    check(mix(p, band, F(1)) == mix(q, band, F(1)), "ungated gap")
    a, b, c, d = (F(i, 10) for i in (2, 3, 6, 9))
    check((a - c) - (b - d) == F(1, 5) and b > a, "interaction")


def sharp_envelope():
    """Enumerate all three-coordinate band vectors on a quarter grid."""
    band = (0, 1, 2)
    values = [tuple(F(i, 4) for i in v) for v in product(range(5), repeat=3) if sum(v) <= 4]
    maxima = {}
    for s in (F(0), F(1, 4), F(3, 5), F(1)):
        mixed = {v: mix(v, band, s) for v in values}
        for p, q in product(values, repeat=2):
            key = (sum(p), sum(q), l1(p, q), s)
            maxima[key] = max(maxima.get(key, F(0)), l1(mixed[p], mixed[q]))
    for (m, n, gap, s), actual in maxima.items():
        delta = abs(m - n)
        expected = max(delta, (1 - s) * gap + s * delta * F(1, 3))
        check(actual == expected, f"sharp bound for {(m, n, gap, s)}")
    print(f"Verified {len(maxima)} sharp-envelope cases on the grid.")


if __name__ == "__main__":
    examples()
    counterexamples()
    sharp_envelope()
    print("All arithmetic checks passed.")
