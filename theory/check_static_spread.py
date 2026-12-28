"""Verify the finite-state example of STATIC_SPREAD.md, without training."""

import mpmath as mp


def check(dim, blocks):
    n = dim + 1
    width = dim // blocks
    assert dim == blocks * width and width % 2 == 0 and blocks >= 2
    p, delta, weight = map(mp.mpf, ("0.4", "0.001", "0.025"))
    angles = [2 * mp.pi * j / n for j in range(n)]
    probs = [(1 + 2*p*mp.cos(t)) / n for t in angles]
    assert min(probs) > 0 and mp.almosteq(sum(probs), 1)
    ratios = [n * sum(probs[j] * probs[(j + i) % n] for j in range(n)) for i in range(n)]
    assert max(ratios) < 2 and mp.almosteq(max(ratios), 1 + 2*p**2)
    for j in range(1, dim//2 + 1):
        coef = sum(a * mp.exp(mp.j*j*t) for a, t in zip(probs, angles))
        assert abs(coef - (p if j == 1 else 0)) < mp.mpf("1e-45")

    def phi(s):
        x = (s + delta)/(1 + delta)
        return x - 1 - mp.log(x)

    def scale(c):
        return weight / (c + weight / (1 + delta)) - delta

    first, other = scale(1-p**2), scale(1)
    assert first > other > 0
    flat_pred = (2*first*(1-p**2) + (dim-2)*other)/dim
    regularizer = weight * (2*phi(first) + (dim-2)*phi(other))/dim

    def block_defect(index, k):
        # Equal radii. Use the half-angle law for spherical/hyperbolic sides.
        freqs = range(index*width//2 + 1, (index+1)*width//2 + 1)
        variances = {j: first if j == 1 else other for j in freqs}
        r2 = 2*sum(variances.values())
        root = mp.sqrt(abs(k))
        fn, inv = (mp.sin, mp.asin) if k > 0 else (mp.sinh, mp.asinh)
        if k > 0:
            assert root * mp.sqrt(r2) < mp.pi/4
        total = 0
        for t in angles:
            chord2 = 4*sum(v*(1 - mp.cos(j*t)) for j, v in variances.items())
            side = 2*inv(fn(root*mp.sqrt(r2)) * mp.sqrt(chord2/(4*r2))) / root
            total += side**2 - chord2
        return total / n

    pos = mp.mpf("0.03")
    defect = block_defect(0, pos)
    neg = mp.findroot(lambda k: defect+block_defect(1, k), (-pos, -2*pos))
    assert defect < 0 and -mp.mpf("0.1") < neg < 0
    residual = abs(defect + block_defect(1, neg))/dim
    assert residual < mp.mpf("1e-45")

    # The other factors predict their origins. Only the positive one changes P.
    pred2 = 2 * first * p**2
    target2 = 2 * first + (width-2)*other
    u, v = mp.sqrt(pos * pred2), mp.sqrt(pos * target2)
    gain = 0
    for prob, t in zip(probs, angles):
        dot = 2*first*p*mp.cos(t)
        arg = mp.cos(u)*mp.cos(v) + mp.sin(u)*mp.sin(v)*dot/mp.sqrt(pred2*target2)
        gain += prob * (pred2 + target2 - 2*dot - mp.acos(arg)**2/pos) / dim
    assert 0 < gain < abs(defect)/dim
    floor = flat_pred + regularizer
    mixed = floor - gain + residual
    assert mixed < floor
    print(f"D={dim} K={blocks} N={n}")
    for label, value in (("positive", pos), ("negative", neg), ("pair mismatch", residual),
                         ("flat prediction", flat_pred), ("mixed prediction", flat_pred - gain),
                         ("one-sign optimum", floor), ("mixed witness", mixed), ("gap", floor-mixed)):
        print(f"  {label:20s} {mp.nstr(value, 16)}")


if __name__ == "__main__":
    with mp.workdps(60):
        check(4, 2)
        check(64, 8)
