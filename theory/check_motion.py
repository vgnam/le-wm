"""Check the finite action example in MOTION_WORLD_MODEL.md. No training."""

import math
import numpy as np


def transported_displacements(width, radius, curvature):
    """Enumerate one block in its radial orthonormal frame, transported to o."""
    axes = np.vstack((np.eye(width), -np.eye(width)))
    x = np.repeat(axes, len(axes), axis=0)
    if curvature < 0:
        y = np.tile(axes, (len(axes), 1))
    else:
        # The conditional outcomes are x and -x with equal probability.
        y = x.copy()
        y[::2] *= -1
    if curvature == 0:
        return radius * (y - x)
    k = math.sqrt(abs(curvature))
    sin, cos = (np.sin, np.cos) if curvature > 0 else (np.sinh, np.cosh)
    t = (x * y).sum(-1, keepdims=True)
    length = np.where(t == 1, 0., 2 * radius)
    if curvature < 0:
        length[t == 0] = np.arccosh(cos(k * radius)**2) / k
    # Radial and transverse components of the initial velocity.
    direction = cos(k * radius) * (t - 1) * x + (y - t * x)
    factor = np.divide(length * sin(k * radius), sin(k * length),
                       out=np.zeros_like(length), where=length > 0)
    velocity = factor * direction
    np.testing.assert_allclose(np.linalg.norm(velocity, axis=1), length[:, 0], atol=1e-12)
    return velocity


def verify(blocks, width, w=0.025, k=0.04):
    assert blocks % 2 == 0 and width >= 2 and 0 < w < 0.5
    s = 1 - 2*w
    radius = math.sqrt(width * s)
    assert 2*radius*math.sqrt(k) < math.pi
    moments = []
    for curvature in (-k, k):
        v = transported_displacements(width, radius, curvature)
        np.testing.assert_allclose(v.mean(0), 0, atol=1e-12)
        cov = v.T @ v / len(v)
        moments.append(cov)
        if curvature < 0:
            side = math.acosh(math.cosh(radius*math.sqrt(k))**2)/math.sqrt(k)
            g = (2*radius**2 + (width-1)*side**2)/width**2
            assert g > 2*s
        else:
            g = 2*s
        np.testing.assert_allclose(cov, g*np.eye(width), atol=1e-12)
    # Blocks are independent. Their displacement means vanish.
    dim = blocks * width
    G = np.zeros((dim, dim))
    for b in range(blocks):
        idx = slice(b*width, (b+1)*width)
        G[idx, idx] = moments[b % 2]
    sign, logdet = np.linalg.slogdet(np.eye(dim) + G/(4*w))
    assert sign == 1
    mixed = w*s - w*logdet/dim
    floor = w*(1-2*w-math.log(1/(2*w)))
    assert -np.trace(G)/(4*dim) <= mixed < floor < 0
    print(f"D={dim}, K={blocks}, nonnegative optimum={floor:.12f}, "
          f"mixed witness={mixed:.12f}, gap={floor-mixed:.12f}")


if __name__ == "__main__":
    verify(2, 2)
    verify(8, 8)
