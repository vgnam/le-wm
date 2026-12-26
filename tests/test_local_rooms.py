import torch

from toy.local_rooms import LocalPCA


def test_affine_plane_and_strength():
    g = torch.Generator().manual_seed(3)
    q = torch.linalg.qr(torch.randn(3, 3, generator=g))[0]
    shift = torch.tensor([2.0, 1.0, -1.0])
    ref = torch.randn(512, 2, generator=g) @ q[:2] + shift
    local = LocalPCA(ref, anchors=16, neighbors=64)
    assert (local.rank == 2).all()
    target = ref[:20, None]
    pred = target + 0.25 * q[2]
    assert torch.allclose(local(pred), target, atol=1e-5)
    assert torch.allclose(local(pred, 0), pred)
    assert abs(local.strength(pred, target) - 1) < 1e-5
    assert abs(local.strength(pred, pred.lerp(target, 0.4)) - 0.4) < 1e-5
    assert local.strength(pred, pred) == 0


def test_projection_gain_identity_with_misspecified_chart():
    g = torch.Generator().manual_seed(7)
    ref = torch.randn(512, 3, generator=g)
    ref[:, 2] = 0
    local = LocalPCA(ref, anchors=1, neighbors=512)
    target = torch.randn(32, 3, generator=g)
    pred = target + 0.1 * torch.randn(32, 3, generator=g)
    u = local.displacement(pred)
    gain = (pred - target).square().sum() - (local(pred) - target).square().sum()
    normal = (pred - target) @ local.normal[0]
    bias = (target - local.center[0]) @ local.normal[0]
    assert torch.allclose(gain, normal.square().sum() - bias.square().sum(), atol=1e-5)
    assert gain < 0
    alpha = local.strength(pred, target)
    assert (pred - alpha * u - target).square().sum() <= (pred - target).square().sum() + 1e-5


def test_uninformative_reference_preserves_predictions():
    local = LocalPCA(torch.zeros(32, 4), anchors=4, neighbors=16)
    pred = torch.randn(5, 3, 4)
    assert torch.equal(local(pred), pred)
    assert local.strength(pred, torch.zeros_like(pred)) == 0
