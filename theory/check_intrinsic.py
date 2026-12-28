"""Finite computations accompanying INTRINSIC_WORLD_MODEL.md. No training.

Run with Python and mpmath. All distances use the space-form cosine laws.
The analytic separation proof concerns q=0. Positive q is an extra check.
"""

import mpmath as mp


def verify(dim, blocks, q):
    n = dim + 1
    width = dim // blocks
    assert dim == blocks * width and blocks >= 2 and width % 2 == 0
    weight, ridge, p, curvature = map(mp.mpf, ("0.025", "0.001", "0.4", "0.04"))
    assert 2 * (p + q) < 1

    def phi(s):
        x = (s + ridge) / (1 + ridge)
        return x - 1 - mp.log(x)

    def optimum(a):
        s = max(0, weight / (a + weight / (1 + ridge)) - ridge)
        h = a * s + weight * phi(s)
        if s > 0:
            assert mp.almosteq(h, weight * mp.log1p((1 + ridge) * a / weight) - ridge * a)
        return s, h

    # The two coordinates of each harmonic have identical variances.
    modes = dim // 2
    second = width // 2 + 1
    amp = {1: p, second: q}
    theta = [2 * mp.pi * i / n for i in range(n)]
    kernel = [(1 + 2 * p * mp.cos(t) + 2 * q * mp.cos(second * t)) / n for t in theta]
    assert min(kernel) > 0 and mp.almosteq(sum(kernel), 1)
    for j in range(1, modes + 1):
        coef = sum(prob * mp.exp(mp.j * j * t) for t, prob in zip(theta, kernel))
        assert abs(coef - amp.get(j, 0)) < mp.mpf("1e-45")

    vals = [optimum(1 - amp.get(j, 0)**2) for j in range(1, modes + 1)]
    variance = [s for s, _ in vals]
    flat_opt = sum(h for _, h in vals) / modes
    regularizer = weight * sum(map(phi, variance)) / modes
    flat_error = mixed_error = mp.mpf(0)
    for b in range(blocks):
        freqs = range(b * width // 2 + 1, (b + 1) * width // 2 + 1)
        k = [curvature, -curvature][b] if b < 2 else 0
        y2 = 2 * sum(variance[j-1] for j in freqs)
        pred2 = 2 * sum(variance[j-1] * amp.get(j, 0)**2 for j in freqs)
        if k > 0:
            assert mp.sqrt(k * y2) < mp.pi / 4
        for t, prob in zip(theta, kernel):
            dot = 2 * sum(variance[j-1] * amp.get(j, 0) * mp.cos(j * t) for j in freqs)
            euclidean = pred2 + y2 - 2 * dot
            distance2 = euclidean
            if pred2 > 0 and k != 0:
                cos_angle = dot / mp.sqrt(pred2 * y2)
                u, v = mp.sqrt(abs(k) * pred2), mp.sqrt(abs(k) * y2)
                if k > 0:
                    arg = mp.cos(u)*mp.cos(v) + mp.sin(u)*mp.sin(v)*cos_angle
                    distance2 = mp.acos(arg)**2 / k
                else:
                    arg = mp.cosh(u)*mp.cosh(v) - mp.sinh(u)*mp.sinh(v)*cos_angle
                    distance2 = mp.acosh(arg)**2 / (-k)
            flat_error += prob * euclidean / dim
            mixed_error += prob * distance2 / dim
    assert abs(flat_error + regularizer - flat_opt) < mp.mpf("1e-45")
    mixed = mixed_error + regularizer
    assert mixed < flat_opt < optimum(1)[1] < weight * phi(0)
    print(f"D={dim} K={blocks} q={q}")
    for name, value in (("collapse", weight * phi(0)), ("no action floor", optimum(1)[1]),
                        ("flat optimum", flat_opt), ("mixed witness", mixed),
                        ("gap", flat_opt - mixed)):
        print(f"  {name:18s} {mp.nstr(value, 16)}")


if __name__ == "__main__":
    with mp.workdps(60):
        for D, K in [(4, 2), (64, 8)]:
            for second_amplitude in (mp.mpf(0), mp.mpf("0.08")):
                verify(D, K, second_amplitude)
