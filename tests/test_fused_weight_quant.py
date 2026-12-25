"""Fused merge + fake quantization of the FT weight against the QuantizationManager reference it
replaces (bit-identical, gradients included)."""

import numpy as np
import pytest
import torch

from model.cupy_utils import HAS_CUPY
from model.modules import ComposedFeatureTransformer, get_feature_cls
from model.modules.feature_transformer import fused_weight_quant as FWQ
from model.modules.features import DEFAULT_FEATURES
from model.quantize import QuantizationConfig, QuantizationManager

needs_cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_CUPY), reason="needs CUDA + CuPy"
)


def _ft(device):
    torch.manual_seed(0)
    ft = ComposedFeatureTransformer(
        get_feature_cls(DEFAULT_FEATURES),
        64,
        QuantizationManager(QuantizationConfig()),
    ).to(device)
    with torch.no_grad():
        for name, p in ft.named_parameters():
            if "virtual" in name:
                p.normal_(std=0.01)
    return ft


def test_segments_follow_declared_layouts():
    ft = _ft("cpu")
    threats, pawn_pairs, k14m9 = ft.features
    segs = FWQ.segments_of(ft.features)
    # K14M9: piece rows with virtual rows for all king buckets, then king rows with one for each
    assert [(w.shape[0], v is None, nb) for w, v, nb in segs] == [
        (59808, True, 1),
        (4560, True, 1),
        (14 * 6528, False, 14),
        (32 * 576, False, 1),
    ]
    weights = [threats.weight, pawn_pairs.weight, k14m9.weight, k14m9.king_weight]
    assert all(w is weight for (w, _, _), weight in zip(segs, weights))

    # merged_weight() is built from the same declaration
    assert threats.merged_weight() is threats.weight
    merged = torch.cat([w + v.repeat(nb, 1) for w, v, nb in segs[2:]])
    assert torch.equal(k14m9.merged_weight(), merged)

    class OtherMerge(torch.nn.Module):
        weight = torch.zeros(2, 2)

        def weight_segments(self):
            return None

        def merged_weight(self):
            return self.weight * 2

    assert FWQ.segments_of([OtherMerge()]) is None


@needs_cuda
def test_fused_weight_path_matches_quantization_manager():
    ft = _ft("cuda")
    qm = ft.quantization
    params = list(ft.parameters())
    merged, bias = ft.merged_weight_and_bias(fake_quantize_weights=True)
    ref_merged = qm.fake_quantize_weights(
        torch.cat([f.merged_weight() for f in ft.features]), "ft_weight"
    )
    ref_bias = qm.fake_quantize_weights(ft.bias, "ft_bias")
    assert torch.equal(merged, ref_merged) and torch.equal(bias, ref_bias)
    g = torch.randn_like(merged)
    got = torch.autograd.grad(merged, params, g, allow_unused=True)
    want = torch.autograd.grad(ref_merged, params, g, allow_unused=True)
    for a, b in zip(got, want):
        assert (a is None and b is None) or torch.equal(a, b)


@needs_cuda
@pytest.mark.parametrize("cols", [1032, 520])
def test_merge_quant_matches_the_torch_chain(cols):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(cols)
    s = 254.0
    nb, nv = 32, 37
    w0 = torch.randn(301, cols, generator=gen, device=dev) * 0.3
    w1 = torch.randn(nb * nv, cols, generator=gen, device=dev) * 0.3
    v = torch.randn(nv, cols, generator=gen, device=dev) * 0.3
    # exact rounding ties
    w0[:7] = (
        torch.randint(-300, 300, (7, cols), generator=gen, device=dev).float() + 0.5
    ) / s
    w1[:5] = (
        torch.randint(-300, 300, (5, cols), generator=gen, device=dev).float() + 0.5
    ) / s
    v[:2] = 0.0
    segs = [(w0, None, 1), (w1, v, nb)]
    assert FWQ.usable(segs)
    out = FWQ.merge_and_fake_quantize(segs, s)
    x = torch.cat([w0, w1 + v.repeat(nb, 1)])
    ref = torch.round(x * s) * (np.float32(1.0) / np.float32(s)).item()
    assert torch.equal(out, ref)


@needs_cuda
def test_weights_the_kernel_cannot_address_use_the_reference():
    """The kernel reads 16-byte-aligned float4s; anything else is left to the reference chain."""
    aligned = torch.zeros(10, 8, device="cuda")
    assert FWQ.usable([(aligned, None, 1)])
    assert not FWQ.usable([(torch.zeros(10, 6, device="cuda"), None, 1)])
    offset = torch.zeros(81, device="cuda")[1:].view(10, 8)
    assert not FWQ.usable([(offset, None, 1)])
    assert not FWQ.usable([(aligned, offset, 1)])
