import pytest
import torch
from toy.curvature import ProductGeometry, exp0
from toy.product_predictor import ProductPredictor, log_origin, windows
from toy.static_spread import logdet_penalty


def test_log_origin_round_trip_through_flat():
    k = torch.tensor([-.1, -.0001, 0., .0001, .1], dtype=torch.double)[:, None]
    k.requires_grad_()
    v = torch.randn(12, 5, 4, dtype=torch.double) * .4
    x = exp0(v, k)
    torch.testing.assert_close(log_origin(x, k), v, rtol=1e-8, atol=1e-10)
    log_origin(x.detach(), k).sum().backward()
    assert torch.isfinite(k.grad).all()


def test_capacity_cross_block_attention_and_gate_gradients():
    torch.manual_seed(11)
    model = ProductPredictor()
    geom = ProductGeometry(32)
    assert sum(p.numel() for p in model.parameters()) == 83488
    z = torch.randn(9, 32, requires_grad=True)
    a = torch.randn(9, 2, requires_grad=True)
    v = model(z, a, geom)
    assert v.shape == z.shape
    cross, = torch.autograd.grad(v[:, :4].sum(), z, retain_graph=True)
    assert cross[:, 4:].abs().sum() > 0
    v.square().sum().backward()
    for g in (geom.raw.grad, a.grad, model.down.grad[:, :, -1]):
        assert torch.isfinite(g).all() and (g.abs().sum(-1) > 0).all()
    torch.testing.assert_close(model(z[:2], a[:2], geom), v[:2], atol=1e-6, rtol=1e-5)


def test_rows_do_not_cross_episode_or_validation_boundaries():
    rows = torch.tensor([0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13])
    frames, actions, valid = windows(rows, 15)
    assert frames[0].tolist() == [0, 1, 2, 3, 3]
    assert actions[0].tolist() == [0, 1, 2, 2, 2, 2, 2, 2]
    assert valid[0].tolist() == [True, True, False, False]
    assert frames[3].tolist() == [5, 6, 7, 9, 13]
    assert valid[3].all() and valid[-1].sum() == 1
    assert frames[-1].tolist() == [13, 14, 14, 14, 14]
    assert torch.isin(actions, rows).all()


def test_multistep_is_differentiable():
    torch.manual_seed(3)
    model = ProductPredictor()
    geom = ProductGeometry(32)
    z = geom.encode(torch.randn(7, 32))
    actions = torch.randn(8, 7, 2, requires_grad=True)
    for a in actions:
        z = geom.advance(z, model(z, a, geom))
    geom.distance2(z, torch.zeros_like(z)).mean().backward()
    assert torch.isfinite(actions.grad).all() and actions.grad[0].abs().sum()>0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires CUDA graphs')
def test_captured_logdet_value_and_gradient_match_eager():
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x = torch.randn(256,32,device='cuda',requires_grad=True)
        for _ in range(3):
            torch.autograd.grad(logdet_penalty(x),x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            value = logdet_penalty(x)
            grad, = torch.autograd.grad(value,x)
        for _ in range(2):
            with torch.no_grad():
                x.normal_()
            graph.replay()
            expected = logdet_penalty(x)
            expected_grad, = torch.autograd.grad(expected,x)
            torch.testing.assert_close(value,expected)
            torch.testing.assert_close(grad,expected_grad)
    stream.synchronize()
