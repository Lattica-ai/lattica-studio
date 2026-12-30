import itertools
import json
import math
import pickle
import random
from pathlib import Path
from unittest import SkipTest

import torch
import pytest

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_op_tracer import Tracer
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.operators.arithmetic.h_add import HomAdd
from lattica_build.operators.arithmetic.h_const_add import HomConstAdd
from lattica_build.operators.arithmetic.h_const_mul import HomConstMul
from lattica_build.operators.arithmetic.h_mul import HomMul
from lattica_build.operators.arithmetic.h_sub import HomSub
from lattica_build.operators.client_ops import Clamp, Softmax
from lattica_build.operators.composite.sequential import SequentialHomOp
from lattica_build.operators.fhe.h_bootstrap import Bootstrap
from lattica_build.operators.fhe.h_mod_switch import HomModSwitch
from lattica_build.operators.fhe.h_ring_switch import HomRingSwitch
from lattica_build.operators.ml.h_batch_norm import HomBatchNorm
from lattica_build.operators.ml.h_conv import HomConv
from lattica_build.operators.polynomials.h_poly_eval_base import HomPolyEvalBase
from lattica_build.operators.polynomials.h_poly_eval_elementwise import HomPolyEvalElementwise
from lattica_build.operators.polynomials.h_poly_indicator import HomHermiteIndicator
from lattica_build.operators.polynomials.h_square import HomSquare
from lattica_build.operators.shape.h_reshape import HomReshape
from lattica_build.operators.shape.h_slice import HomSlice
from lattica_build.operators.shape.h_squeeze import HomSqueeze
from lattica_build.operators.shape.h_unsqueeze import HomUnsqueeze
from lattica_build.operators.slots.h_conj import HomConj
from lattica_build.operators.slots.h_expand import HomExpand
from lattica_build.operators.slots.h_periodic_extend import HomPeriodicExtend
from lattica_build.operators.slots.h_real_imag import HomCombineRealImag, HomSplitRealImag
from lattica_build.operators.slots.h_rotate_sum import HomRotateSum
from lattica_build.operators.slots.h_rotate_sum_elementwise import HomRotateSumElementwise
from lattica_build.operators.slots.h_running_sum import HomRunningSum
from lattica_build.operators.slots.h_sum_slots import HomSumSlots
from lattica_build.params.params import HomParams, InsecureRing, SecurityPreset
from lattica_build.params.shape_tracing import has_zero_padding
from lattica_build.serialization.clear_execution import run_clear_section

# A toy ring whose size bound no chain here reaches.
TOY_RING = InsecureRing(log_n=8, max_log_qp=10 ** 4)


def _slot_op_clear(op, x, n_slots):
    """Clear execution of the slot operator `op` on `x` in a traced pipeline (a slot operator runs in clear only
    there), the slot axis of `x` holding n_slots values. Returns the result and the ring size internal_n."""
    params = HomParams(preset=TOY_RING, full_q_list_precision=((60,),) * 4,
                       pt_scale=2**30, n_slots=n_slots)
    pipeline = HomomorphicPipeline(hom=op, input_shape=tuple(x.shape))
    return pipeline.forward_clear(x, hom_params=params), params.internal_n


def test_leaf_clear_execution_and_data():
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    add = HomAdd()
    assert torch.equal(add(x, x), x + x)

    mul = HomMul(axis_sum=1)
    assert torch.equal(mul(x, x), (x * x).sum(dim=1))

    const_mul = HomConstMul(dims=(3,))
    const_mul.set_data(torch.tensor([2.0, 3.0, 4.0]))
    assert torch.equal(const_mul(x), x * torch.tensor([2.0, 3.0, 4.0]))

    assert torch.equal(HomReshape((3, 2))(x), x.reshape(3, 2))
    assert torch.equal(HomSlice(1, slice(1, None))(x), x[:, 1:])
    assert torch.equal(HomUnsqueeze(0)(x), x.unsqueeze(0))
    assert torch.equal(HomSqueeze(0)(x[:1]), x[:1].squeeze(0))


def test_slot_client_and_fhe_clear_execution():
    x = torch.arange(8, dtype=torch.float32)
    expanded, internal_n = _slot_op_clear(HomExpand(), x, 8)
    assert torch.equal(expanded, x.unsqueeze(1).expand(8, internal_n))
    z = torch.complex(x, -x)
    assert torch.equal(HomConj()(z), z.conj())
    assert torch.equal(_slot_op_clear(HomRotateSum((1,), add_identity_rotation=True), x, 8)[0], x + x.roll(-1, -1))
    assert torch.equal(_slot_op_clear(HomRunningSum(), x, 8)[0], x.cumsum(-1))
    assert torch.equal(_slot_op_clear(HomSumSlots(nb_cols=2), x, 8)[0], x.reshape(4, 2).sum(0))
    assert torch.equal(HomModSwitch()(x), x)
    assert torch.equal(Bootstrap()(x), x)
    assert torch.equal(HomRingSwitch()(x), x)
    params = HomParams(preset=TOY_RING, full_q_list_precision=((60,),) * 4, pt_scale=2**30)
    pipeline = HomomorphicPipeline(client_pre=[Clamp(0, 8)], hom=HomModSwitch(), input_shape=x.shape)
    assert torch.equal(pipeline.forward_clear(x, hom_params=params), x)

    probabilities = Softmax(-1)(x)
    assert torch.allclose(probabilities.sum(), torch.tensor(1.0))
    assert torch.equal(Clamp(2, 5)(x), x.clamp(2, 5))


@pytest.mark.parametrize('op', [HomExpand(), HomRotateSum((1,)), HomRotateSumElementwise((0,)),
                               HomRunningSum(), HomSumSlots(nb_cols=2)])
def test_slot_op_clear_outside_a_traced_pipeline_raises(op):
    """Without a trace, a slot operator's slot axis and ring size are unknown: it does not guess them."""
    with pytest.raises(RuntimeError, match='traced pipeline'):
        op(torch.arange(8.))


@pytest.mark.parametrize('axis', [0, 1, -1, -2])
def test_expand_clear_inserts_the_values_axis_as_traced(axis):
    """The values axis goes where infer_output_shape inserts it: in the input's axes, so -1 and -2 of a vector
    both put it first."""
    x = torch.tensor([2., 3., 5., 7.])
    result, internal_n = _slot_op_clear(HomExpand(expand_axis=axis), x, 4)
    expected = x[:, None].expand(4, internal_n)
    if axis == 1:
        expected = expected.T
    torch.testing.assert_close(result, expected)


def test_expand_clear_preserves_batch_dimensions():
    x = torch.arange(8.).reshape(2, 4)
    result, internal_n = _slot_op_clear(HomExpand(expand_axis=1), x, 4)
    assert result.shape == (2, 4, internal_n)
    for slot in range(internal_n):
        torch.testing.assert_close(result[:, :, slot], x)


@pytest.mark.parametrize('axis', [0, 1])
def test_expand_clear_takes_a_padded_slot_axis(axis):
    """3 values in a period of 4: the output of the padding is dropped, one output per value remains."""
    x = torch.tensor([2., 3., 5.])
    result, internal_n = _slot_op_clear(HomExpand(expand_axis=axis), x, 4)
    expected = x[:, None].expand(3, internal_n)
    torch.testing.assert_close(result, expected.T if axis == 1 else expected)


def test_periodic_extend_makes_the_length_the_n_slots():
    """A sum after it takes the 8 repeated values, the zero padding of the period of 4 included, not one period."""
    result, _ = _slot_op_clear(SequentialHomOp(HomPeriodicExtend(8), HomSumSlots()), torch.tensor([2., 3., 5.]), 4)
    torch.testing.assert_close(result, torch.tensor([20.]))


def test_periodic_extend_fills_each_ring_and_repeats_dim_in_client_sections():
    """Without a length the client fills the small ring's 2^5 slots and hom its own n/2. client_post repeats rows, up
    to more than the ring's slots."""
    x = torch.arange(8.).reshape(2, 4)
    small_ring = InsecureRing(log_n=6, max_log_qp=TOY_RING.max_log_qp)
    pipeline = HomomorphicPipeline(client_pre=[HomPeriodicExtend(dim=1)],
                                   hom=SequentialHomOp(HomRingSwitch(small_ring), HomPeriodicExtend()),
                                   client_post=[HomPeriodicExtend(256, dim=0)], input_shape=(2, 4))
    for log_n in (7, 8):
        ring = InsecureRing(log_n=log_n, sk_hw=64, max_log_qp=TOY_RING.max_log_qp)
        params = HomParams(preset=ring, full_q_list_precision=((60, 30),), pt_scale=2**30)
        torch.testing.assert_close(pipeline.forward_clear(x, hom_params=params), x.repeat(128, 2 ** log_n // 8))


@pytest.mark.parametrize('in_client, dim, length', [(True, None, 8), (True, 0, 0), (True, 0, 6), (False, 0, 8),
                                                    (False, None, 2), (False, None, 12), (False, None, 256)])
def test_periodic_extend_rejects(in_client, dim, length):
    """A client section without dim or with a length that is 0 or no multiple of 4, and hom with a dim or with a length
    that is under n_slots, no power of two, or over the 128 slots."""
    params = HomParams(preset=TOY_RING, full_q_list_precision=((60,),) * 4, pt_scale=2**30, n_slots=4)
    op = HomPeriodicExtend(length, dim)
    sections = dict(client_pre=[op], hom=HomModSwitch()) if in_client else dict(hom=op)
    with pytest.raises(ValueError, match='PeriodicExtend'):
        HomomorphicPipeline(**sections, input_shape=(4,)).serialize(params)


def test_serialized_clear_execution_expands_to_ring_size():
    """Each extracted value fills a whole ciphertext: internal_n slots, like the decrypted output."""
    pipeline = HomomorphicPipeline(hom=HomExpand(expand_axis=1), input_shape=(8,))
    params = HomParams(preset=TOY_RING, full_q_list_precision=((60,),) * 4,
                       pt_scale=2**30, n_slots=8)
    graph, _ = pipeline.serialize(params)
    section = json.loads(graph)['pipeline_sections']['hom']
    x = torch.arange(8.)
    result = run_clear_section(section, [x], lambda path: pytest.fail('No weights expected'))
    torch.testing.assert_close(result, x[None, :].repeat(params.internal_n, 1))


def test_expand_then_matmul_clear_matches_the_ciphertext_layout():
    """Expand feeds a MatMul whose data is one block of internal_n records. Expand takes log2(8) = 3 levels and the
    MatMul one, so the chain has 5 primes: the output keeps the last."""
    from lattica_build.operators.ml.h_mat_mul import HomMatMul

    params = HomParams(preset=TOY_RING, full_q_list_precision=((60,),) * 5,
                       pt_scale=2**30, n_slots=8)
    db = torch.randn(1, params.internal_n, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    matmul = HomMatMul(dims=tuple(db.shape), mul_axis=-1)
    matmul.set_data(db)
    pipeline = HomomorphicPipeline(hom=SequentialHomOp(HomExpand(expand_axis=1), matmul), input_shape=(8,))
    x = torch.randn(8, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(pipeline.forward_clear(x, hom_params=params), db @ x)


def test_running_sum_clear_takes_a_padded_slot_axis():
    """3 values in a period of 4: the running sum of the 3 values."""
    x = torch.tensor([2., 3., 5.])
    result, _ = _slot_op_clear(HomRunningSum(), x, 4)
    torch.testing.assert_close(result, x.cumsum(-1))


def test_running_sum_clear_uses_only_the_logical_axis():
    x = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]])
    result, _ = _slot_op_clear(HomRunningSum(cumsum_axis=0), x, 4)
    torch.testing.assert_close(result, torch.tensor([[1., 2., 3., 4.], [6., 8., 10., 12.]]))


@pytest.mark.parametrize('include_identity', [False, True])
@pytest.mark.parametrize('perform_sum', [False, True])
def test_rotate_sum_clear_counts_each_requested_view_once(include_identity, perform_sum):
    x = torch.tensor([1., 2., 4., 8.])
    views = [torch.tensor([2., 4., 8., 1.])]
    if perform_sum or include_identity:
        views.insert(0, x)
    expected = sum(views) if perform_sum else torch.stack(views)
    result, _ = _slot_op_clear(HomRotateSum([1], perform_sum, include_identity), x, 4)
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize('n_axis,elements_axis', [(0, 1), (0, -1), (1, 0), (1, -1), (-1, 0), (-1, 1)])
@pytest.mark.parametrize('rotations', [(0,), (0, 1, -3), (2, -1, 5)])
@pytest.mark.parametrize('width,n_slots', [(8, 8), (256, 128)])
def test_rotate_sum_elementwise_clear_uses_traced_layout(n_axis, elements_axis, rotations, width, n_slots):
    """Each element rotates within its own ciphertext, on the traced slot axis, before reduction."""
    shape = [2, 2, 2]
    shape[n_axis] = width
    shape[elements_axis] = len(rotations)
    x = torch.arange(shape[0] * shape[1] * shape[2], dtype=torch.float64).reshape(shape)
    op = HomRotateSumElementwise(rotations, elements_axis)
    pipeline = HomomorphicPipeline(hom=op, input_shape=shape, n_axis=n_axis)
    params = HomParams(preset=TOY_RING, full_q_list_precision=((60,),) * 4,
                       pt_scale=2**30, n_slots=n_slots)
    output_axis = n_axis % x.ndim - (elements_axis % x.ndim < n_axis % x.ndim)
    positions = torch.arange(width)
    expected = sum(x.select(elements_axis, i).index_select(
        output_axis, positions // n_slots * n_slots + (positions + rotation) % n_slots)
        for i, rotation in enumerate(rotations))

    artifact = pipeline.serialize(params)
    section = json.loads(artifact[0])['pipeline_sections']['hom']
    for attr in ('n_slots', 'active_rows', 'active_cols', 'pt_scale'):
        assert section['output'][attr] == section['input_values'][0][attr]
    torch.testing.assert_close(pipeline.forward_clear(x, artifact=artifact), expected)


def test_rotate_sum_elementwise_clear_uses_an_intermediate_period():
    x = torch.arange(16.).reshape(2, 8)
    pipeline = HomomorphicPipeline(hom=SequentialHomOp(HomSumSlots(nb_cols=4),
                                                       HomRotateSumElementwise((0, 1))), input_shape=x.shape)
    params = HomParams(preset=TOY_RING, full_q_list_precision=((60,),) * 4,
                       pt_scale=2**30, n_slots=8)
    sums = x[:, :4] + x[:, 4:]
    torch.testing.assert_close(pipeline.forward_clear(x, hom_params=params), sums[0] + sums[1].roll(-1))


@pytest.mark.parametrize('batched', [False, True])
def test_convolution_clear_requires_packed_images(batched):
    image = torch.ones((1, 5, 5), dtype=torch.float64)
    op = HomConv(1, 1, kernel_size=3, stride=2, padding=1)
    op.set_data(torch.ones((1, 1, 3, 3), dtype=torch.float64))
    if batched:
        image = image.unsqueeze(0)
    with pytest.raises(ValueError, match='unbatched packed tensor'):
        op(image)


def test_convolution_clear_groups_dilation_and_bias():
    image = torch.arange(2 * 6 * 8., dtype=torch.float64).reshape(2, 6, 8)
    weight = torch.arange(18., dtype=torch.float64).reshape(2, 1, 3, 3)
    bias = torch.tensor([2., -3.], dtype=torch.float64)
    op = HomConv(2, 2, 3, stride=(2, 1), padding=1, groups=2, bias=True,
                 dilation=2, image_hw=(6, 8))
    op.set_data(weight, bias)
    dense = torch.nn.functional.conv2d(image, weight, bias, padding=2,
                                       dilation=2, groups=2)
    expected = torch.zeros_like(dense)
    expected[:, ::4, ::2] = dense[:, ::4, ::2]
    torch.testing.assert_close(op(image.flatten(1)), expected.flatten(1))



@pytest.mark.parametrize("delta", [1.0, 0.25, "per channel"])
def test_conv_bn_fused_clear_matches_torch(delta):
    """HomConvBnFused folds the batch norm in set_data: in the clear it is torch's conv then BatchNorm2d, times delta,
    one number or one per output channel."""
    from lattica_build.operators.ml.h_conv import HomConvBnFused

    torch.manual_seed(0)
    c_in, c_out, hw = 4, 8, (4, 4)
    conv = torch.nn.Conv2d(c_in, c_out, 3, padding=1, bias=False).double()
    bn = torch.nn.BatchNorm2d(c_out).double().eval()
    with torch.no_grad():
        for tensor, (low, high) in ((bn.running_mean, (-1, 1)), (bn.running_var, (0.5, 2)),
                                    (bn.weight, (0.5, 2)), (bn.bias, (-1, 1))):
            tensor.uniform_(low, high)
    if delta == "per channel":
        delta = torch.linspace(0.25, 2, c_out, dtype=torch.float64)
    x = torch.randn(c_in, *hw, dtype=torch.float64)

    op = HomConvBnFused(c_in, c_out, 3, stride=1, padding=1, image_hw=hw)
    op.set_data(conv.weight.detach(), None, bn.running_mean, bn.running_var,
                bn.weight.detach(), bn.bias.detach(), bn.eps, delta)

    with torch.no_grad():
        expected = torch.as_tensor(delta)[..., None, None] * bn(conv(x[None]))[0]
    torch.testing.assert_close(op(x.flatten(1)), expected.flatten(1))

def test_polynomial_clear_prepends_coefficient_batch_dimensions():
    x = torch.tensor([[0., .25], [.5, 1.]], dtype=torch.float64)
    # Chebyshev coefficients, lowest degree first, of x and 2*x**2 - 1.
    op = HomPolyEvalBase([[0., 1., 0.], [0., 0., 1.]])
    torch.testing.assert_close(op(x), torch.stack((x, 2 * x.square() - 1)))


def test_polynomial_elementwise_takes_each_elements_own_polynomial():
    """Coefficients per row, shared along the row (a size-1 axis): row 0 evaluates x, row 1 2*x**2 - 1. The traced
    pipeline gives the same."""
    x = torch.tensor([[0., .25, -.5], [.5, 1., -1.]], dtype=torch.float64)
    op = HomPolyEvalElementwise(dims=(2, 1, 3)).set_data(
        torch.tensor([[[0., 1., 0.]], [[0., 0., 1.]]], dtype=torch.float64))
    expected = torch.stack((x[0], 2 * x[1].square() - 1))
    torch.testing.assert_close(op(x), expected)
    pipeline = HomomorphicPipeline(hom=op, input_shape=(2, 3))
    params = HomParams(preset=TOY_RING, full_q_list_precision=((60,),) * 4, pt_scale=2**30)
    torch.testing.assert_close(pipeline.forward_clear(x, hom_params=params), expected)


@pytest.mark.parametrize("num_bins", [4, 8])
def test_hermite_indicator_is_exact_and_flat_at_the_points(num_bins):
    op = HomHermiteIndicator(num_bins, left=0, right=2)
    points = torch.arange(num_bins + 1, dtype=torch.float64) * 2 / num_bins
    torch.testing.assert_close(op(points), torch.eye(num_bins + 1, dtype=torch.float64)[1:], atol=1e-10, rtol=0)
    # zero slope: off a point by eps, the outputs move by O(eps^2), so 10x closer moves them about 100x less
    for sign in (1, -1):
        far, near = ((op(points + sign * eps) - op(points)).abs().max() for eps in (1e-3, 1e-4))
        assert far > 50 * near


def test_composites_and_pipeline_clear_execution():
    scale = HomConstMul(dims=(2,))
    scale.set_data(torch.tensor([2.0, 3.0]))
    graph = SequentialHomOp(scale, Clamp(0, 5))
    x = torch.tensor([1.0, 2.0])
    assert torch.equal(graph.forward_clear(x), torch.tensor([2.0, 5.0]))

    pipeline = HomomorphicPipeline(
        client_pre=[Clamp(0, 2)],
        hom=scale,
        client_post=[Clamp(0, 3)],
        input_shape=(2,),
    )
    expected = (x.clamp(0, 2) * torch.tensor([2.0, 3.0])).clamp(0, 3)
    params = HomParams(preset=TOY_RING, full_q_list_precision=((60,),) * 4, pt_scale=2**30)
    assert torch.equal(pipeline.forward_clear(x, hom_params=params), expected)


@pytest.mark.parametrize("c_in,c_out,hw,kernel,stride,padding,groups", [
    (4, 4, (4, 4), 3, 1, 1, 1),     # same layout
    (4, 8, (4, 4), 3, 2, 1, 1),     # strided, re-interleaved to 8 channels
    (8, 10, (1, 1), 1, 1, 0, 1),    # the FC head: 10 channels in 16 slots
    (4, 8, (4, 4), 3, 1, 1, 2),     # two groups, each from 2 channels to 4
    (4, 4, (4, 4), 3, 1, 1, 4),     # depthwise
])
def test_mux_conv_clear_matches_torch(c_in, c_out, hw, kernel, stride, padding, groups):
    """HomMuxConv in the clear: unpack, conv2d, pack into the output layout."""
    from lattica_build.operators.ml.h_mux_conv import HomMuxConv, MuxLayout

    torch.manual_seed(0)
    x = torch.randn(c_in, *hw, dtype=torch.float64)
    weight = torch.randn(c_out, c_in // groups, kernel, kernel, dtype=torch.float64)
    bias = torch.randn(c_out, dtype=torch.float64)
    conv = HomMuxConv(weight.shape, hw, stride=stride, padding=padding, groups=groups)
    conv.set_data(weight)
    vec = MuxLayout(c_in, *hw).pack(x)

    expected = torch.nn.functional.conv2d(x[None], weight, stride=stride, padding=padding, groups=groups)[0]
    out = conv.forward_clear(vec)
    assert torch.allclose(out[MuxLayout(c_out, *conv.output_hw).slot_map()], expected)
    assert int((out != 0).sum()) <= expected.numel()

    conv_bias = HomMuxConv(weight.shape, hw, stride=stride, padding=padding, bias=True, groups=groups)
    conv_bias.set_data(weight, bias)
    out = conv_bias.forward_clear(vec)
    assert torch.allclose(out[MuxLayout(c_out, *conv.output_hw).slot_map()], expected + bias[:, None, None])


def _batch_norm_2d(channels):
    """torch's BatchNorm2d in eval mode, with random statistics, scale and shift."""
    bn = torch.nn.BatchNorm2d(channels).double().eval()
    with torch.no_grad():
        for tensor, (low, high) in ((bn.running_mean, (-1, 1)), (bn.running_var, (0.5, 2)),
                                    (bn.weight, (0.5, 2)), (bn.bias, (-1, 1))):
            tensor.uniform_(low, high)
    return bn


def test_batch_norm_clear_matches_torch():
    """HomBatchNorm with dims (C, 1), on images packed as [C, H * W], is torch's BatchNorm2d."""
    torch.manual_seed(0)
    channels, hw = 3, (4, 4)
    bn = _batch_norm_2d(channels)
    x = torch.randn(channels, *hw, dtype=torch.float64)

    op = HomBatchNorm((channels, 1)).set_data(
        bn.running_mean, bn.running_var, bn.weight.detach(), bn.bias.detach(), bn.eps)
    out = op.forward_clear(x.reshape(channels, -1))

    with torch.no_grad():
        expected = bn(x[None])[0]
    assert torch.allclose(out, expected.reshape(channels, -1))


@pytest.mark.parametrize("delta", [1.0, 0.25])
def test_mux_conv_bn_fused_clear_matches_torch(delta):
    """HomMuxConvBnFused folds the batch norm in set_data: in the clear it is torch's
    conv then BatchNorm2d, times delta."""
    from lattica_build.operators.ml.h_mux_conv import HomMuxConvBnFused, MuxLayout

    torch.manual_seed(0)
    c_in, c_out, hw = 4, 8, (4, 4)
    conv = torch.nn.Conv2d(c_in, c_out, 3, stride=2, padding=1, bias=False).double()
    bn = _batch_norm_2d(c_out)
    x = torch.randn(c_in, *hw, dtype=torch.float64)

    op = HomMuxConvBnFused(tuple(conv.weight.shape), hw, stride=2, padding=1)
    op.set_data(conv.weight.detach(), None, bn.running_mean, bn.running_var,
                bn.weight.detach(), bn.bias.detach(), bn.eps, delta)
    out = op.forward_clear(MuxLayout(c_in, *hw).pack(x))

    with torch.no_grad():
        expected = delta * bn(conv(x[None]))[0]
    assert torch.allclose(out[MuxLayout(c_out, *op.output_hw).slot_map()], expected)


def _ciphertext_slot_sums(x, n_slots, nb_cols_list, internal_n):
    """Independent oracle: x zero-padded to its period n_slots and repeated over the
    ring's internal_n slots; each SumSlots(nb_cols) adds the slots rotated by every multiple of
    nb_cols, leaving period nb_cols. Read back at x's positions."""
    slots = torch.nn.functional.pad(x, (0, n_slots - len(x))).repeat(internal_n // n_slots)
    for nb_cols in nb_cols_list:
        slots = sum(slots.roll(-m * nb_cols) for m in range(n_slots // nb_cols))
        n_slots = nb_cols
    return slots[:len(x)]


def test_sum_slots_clear_matches_the_ciphertext():
    """The clear graph sums the slots the ciphertext does: 28 values zero-padded to their
    32-slot period, so padding and data mix in every sum."""
    x = torch.randn(28, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    pipeline = HomomorphicPipeline(hom=HomSumSlots(nb_cols=4, reduce_output=False), input_shape=(28,))
    params = HomParams(preset=SecurityPreset.N13_UNIFORM_TERNARY, full_q_list_precision=((61,), (61, 30)),
                       pt_scale=2 ** 44, n_slots=32)
    graph, _ = pipeline.serialize(params)
    section = json.loads(graph)['pipeline_sections']['hom']
    result = run_clear_section(section, [x], lambda path: pytest.fail('No weights expected'))
    torch.testing.assert_close(result, _ciphertext_slot_sums(x, 32, (4,), params.internal_n))


def test_sum_slots_output_period():
    """The output's period is nb_cols."""
    value = HomValue(tensor_shape=(32,), n_axis=-1)
    assert HomSumSlots(nb_cols=512).infer_output_shape(value.make_copy(n_slots=4096)).n_slots == 512
    assert HomSumSlots(nb_cols=512).infer_output_shape(value, internal_n=4096).n_slots == 512


def test_sum_slots_rejects_a_slot_axis_not_a_multiple_of_nb_cols():
    """Without reduce_output, 28 values summed 8 apart would end in the middle of a period of the output."""
    value = HomValue(tensor_shape=(28,), n_axis=0, n_slots=32)
    with pytest.raises(ValueError, match=r'HomSumSlots with reduce_output=False takes a slot axis of at most nb_cols=8 '
                                         r'values or a multiple of nb_cols: got 28'):
        HomSumSlots(nb_cols=8, reduce_output=False).infer_output_shape(value, internal_n=128)


class _CombinedWithSumOfSquares(HomOp):
    """x combined with its squares summed nb_cols apart and kept on its slot axis (period nb_cols, a level below x),
    then summed."""

    def __init__(self, combine: HomOp, sum_first: bool, nb_cols: int = 1):
        super().__init__()
        self.square, self.combine, self.sum_first = HomSquare(), combine, sum_first
        self.sum_kept = HomSumSlots(nb_cols=nb_cols, reduce_output=False)
        self.total = HomSumSlots()

    def forward(self, x):
        squares = self.sum_kept(self.square(x))
        return self.total(self.combine(squares, x) if self.sum_first else self.combine(x, squares))


@pytest.mark.parametrize('sum_first', [False, True], ids=['x_first', 'sum_first'])
@pytest.mark.parametrize('combine, length', [(HomMul, 32), (HomAdd, 32), (HomMul, 28)],
                         ids=['mul', 'add', 'mul-padded'])
def test_binary_op_output_takes_the_longer_period(combine, length, sum_first):
    """A period-1 value combined with a 32-slot one has period 32, in either order and at either level: the SumSlots
    after it sums all 32. A product keeps the zero padding of 28 values."""
    x = torch.rand(length, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    result, _ = _slot_op_clear(_CombinedWithSumOfSquares(combine(), sum_first), x, 32)
    squares = (x ** 2).sum()
    expected = (x * squares).sum() if combine is HomMul else (x + squares).sum()
    torch.testing.assert_close(result, expected.reshape(1))


class _TimesSquaresSummedOverRows(HomOp):
    """x of shape (3, 32) times its squares summed over axis 0 (shape (32,), a level below x), then summed."""

    def __init__(self, squares_first: bool):
        super().__init__()
        self.square, self.mul, self.total = HomSquare(axis_sum=0), HomMul(), HomSumSlots()
        self.squares_first = squares_first

    def forward(self, x):
        squares = self.square(x)
        return self.total(self.mul(squares, x) if self.squares_first else self.mul(x, squares))


@pytest.mark.parametrize('squares_first', [False, True], ids=['x_first', 'squares_first'])
def test_binary_op_output_keeps_the_broadcast_shape(squares_first):
    """The product stays (3, 32) though the lower input is (32,): the SumSlots after it reads that shape."""
    x = torch.rand(3, 32, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    result, _ = _slot_op_clear(_TimesSquaresSummedOverRows(squares_first), x, 32)
    torch.testing.assert_close(result, (x * (x ** 2).sum(0)).sum(-1, keepdim=True))


@pytest.mark.parametrize('combine, verb, length, n_slots', [
    (HomAdd, 'add', 28, 32), (HomAdd, 'add', 300, 128), (HomSub, 'subtract', 28, 32),
], ids=['add-sub_ring', 'add-last_ring', 'sub-sub_ring'])
def test_add_rejects_a_period_1_value_on_zero_padding(combine, verb, length, n_slots):
    """28 values in a 32-slot period, or 300 over rings of 128: a value in every slot would fill the padding."""
    x = torch.rand(length, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    with pytest.raises(ValueError, match=rf'Cannot {verb} ciphertexts of periods \(n_slots\) {n_slots} and 1 '
                                         rf'with {length} values on the slot axis'):
        _slot_op_clear(_CombinedWithSumOfSquares(combine(), sum_first=False), x, n_slots)


def test_const_add_rejects_a_shorter_period_on_zero_padding():
    """24 values summed 8 apart and kept (n_slots 8, repeated over the ring), plus a 24-value constant: the result has
    n_slots internal_n, and the repeats of the sums would fill its zero padding."""
    x = torch.rand(24, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    const_add = HomConstAdd(dims=(24,))
    const_add.set_data(torch.rand(24, dtype=torch.float64, generator=torch.Generator().manual_seed(1)))
    with pytest.raises(ValueError, match=r'Cannot add a constant to a ciphertext of period \(n_slots\) 8 with 24 '
                                         r'values on the slot axis'):
        _slot_op_clear(SequentialHomOp(HomSumSlots(nb_cols=8, reduce_output=False), const_add), x, 32)


@pytest.mark.parametrize('length, n_slots, padded', [
    (28, 32, True), (32, 32, False),                            # fewer values than the period
    (28, 8, False),                                             # repeats of a shorter period
    (256, 128, False), (300, 128, True),                        # whole rings, the last one full or not
    (261, 32, True), (300, 32, False),                          # a shorter period: 5 or 44 values in the last ring
])
def test_has_zero_padding(length, n_slots, padded):
    value = HomValue(tensor_shape=(length,), n_axis=0, n_slots=n_slots)
    assert has_zero_padding(value, internal_n=128) is padded


def test_binary_op_rejects_periods_neither_equal_nor_1():
    x = torch.rand(32, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    with pytest.raises(ValueError, match=r'Cannot combine ciphertexts of periods \(n_slots\) 2, 32: the periods must '
                                         r'be equal, or one of them 1'):
        _slot_op_clear(_CombinedWithSumOfSquares(HomMul(), sum_first=False, nb_cols=2), x, 32)


def test_clear_execution_does_not_trace():
    tensors = {}
    with Tracer(tensors) as tracer:
        result = HomAdd().forward_clear(torch.tensor([1.0]), torch.tensor([2.0]))
        composite_result = SequentialHomOp(Clamp(0, 2)).forward_clear(torch.tensor([3.0]))
    assert torch.equal(result, torch.tensor([3.0]))
    assert torch.equal(composite_result, torch.tensor([2.0]))
    assert tracer.recorded_ops == []
    assert "value" not in Tracer.serialize_hom_val(HomValue(tensor_shape=(1,)))


def test_mnist_composite_example_predicts_known_digits():
    """The example's clear model on the MNIST test set."""
    from lattica_build.examples.advanced import mnist_fc

    images, labels = mnist_fc.load_test_set()
    example = mnist_fc.Pipeline(batch_size=len(labels))
    predictions = example.build_pipeline().forward_clear(images, hom_params=example.build_params()).argmax(dim=-1)
    accuracy = (predictions == labels).float().mean()
    assert accuracy >= 0.97, f"clear MNIST accuracy was only {accuracy.item():.2%}"


def test_forward_clear_runs_a_built_artifact_without_serializing(tmp_path, monkeypatch):
    """forward_clear on the artifact of build(), its zip's path, or its bytes gives the result it gives with the
    params, and does not serialize the pipeline again."""
    from lattica_build.build import build
    from lattica_build.examples.advanced import mnist_fc

    example = mnist_fc.Pipeline()
    pipeline = example.build_pipeline()
    params = example.build_params()
    x = torch.rand(example.input_shape)
    expected = pipeline.forward_clear(x, hom_params=params)

    artifact = build(pipeline, params, tmp_path / "mnist.zip")
    serialized = HomomorphicPipeline.load(artifact.path)

    def no_serialize(*args, **kwargs):
        pytest.fail("forward_clear serialized the pipeline although it was given an artifact")

    monkeypatch.setattr(pipeline, "serialize", no_serialize)
    for given in (artifact, artifact.path, str(artifact.path), serialized):
        assert torch.equal(pipeline.forward_clear(x, artifact=given), expected)


def test_forward_clear_uses_the_artifact_over_hom_params(tmp_path, monkeypatch):
    """Given an artifact and hom_params, forward_clear runs the artifact; given neither, it raises."""
    from lattica_build.build import build
    from lattica_build.examples.advanced import mnist_fc

    example = mnist_fc.Pipeline()
    pipeline = example.build_pipeline()
    params = example.build_params()
    x = torch.rand(example.input_shape)
    expected = pipeline.forward_clear(x, hom_params=params)
    artifact = build(pipeline, params, tmp_path / "mnist.zip")

    def no_serialize(*args, **kwargs):
        pytest.fail("forward_clear serialized the pipeline although it was given an artifact")

    monkeypatch.setattr(pipeline, "serialize", no_serialize)
    assert torch.equal(pipeline.forward_clear(x, hom_params=params, artifact=artifact), expected)
    with pytest.raises(TypeError, match="needs hom_params to serialize the pipeline, or an artifact"):
        pipeline.forward_clear(x)


def test_bitonic_sort_composite_example_sorts_input():
    from lattica_build.examples.advanced import bitonic_sort
    example = bitonic_sort.Pipeline()
    pipeline = example.build_pipeline()
    values = example.get_example_pt()
    result = pipeline.forward_clear(values, hom_params=example.build_params())
    expected = example.compute_expected(values)
    example.verify_results(result, expected)


def test_resnet_composite_example_matches_pretrained_model():
    from lattica_build.examples.advanced import resnet20

    examples_data = (
        Path(__file__).resolve().parents[1]
        / "lattica_build/examples/advanced/data"
    )
    cifar_batch_path = examples_data / "cifar10_test_batch"
    if not cifar_batch_path.exists():
        raise SkipTest("local CIFAR-10 test fixture is not available")

    with cifar_batch_path.open("rb") as batch_file:
        batch = pickle.load(batch_file, encoding="bytes")

    sample_index = random.Random(0).randrange(len(batch[b"labels"]))
    raw_image, _ = resnet20.Pipeline.load_cifar_sample(sample_index)
    example = resnet20.Pipeline()
    pipeline = example.build_pipeline()
    params = example.build_params()
    reference_model = example._model
    with torch.no_grad():
        expected_class = reference_model(
            resnet20.Pipeline.normalize(raw_image).to(torch.float32).reshape(1, 3, 32, 32)
        ).argmax(dim=-1).item()

    # The client packs the pixels in [0, 1]; client_pre normalizes them and client_post leaves
    # the ten class probabilities.
    result = pipeline.forward_clear(
        example.pack_image(raw_image),
        hom_params=params,
    )
    assert result.shape[-1] == resnet20.N_CLASSES
    assert torch.isclose(result.sum(), torch.tensor(1.0, dtype=result.dtype))
    predicted_class = result.argmax().item()
    assert predicted_class == expected_class, (
        f"clear ResNet predicted {predicted_class} for CIFAR sample "
        f"{sample_index}, expected pretrained-model class {expected_class}"
    )


def test_cifar10_w3wqg_gives_its_torch_models_logits():
    """cifar10_w3wqg on a test image: its clear logits are its torch model's, with zero imaginary parts."""
    from lattica_build.examples.advanced import cifar10_w3wqg

    example = cifar10_w3wqg.Pipeline()
    pipeline = example.build_pipeline()
    graph = example.build_graph()
    assert graph.bootstrap.short_cosine
    head = graph.head.h_weight
    assert not head.with_modswitch
    assert head.max_rotation_keys == 44
    image, _ = example.load_cifar_sample(0)
    logits = pipeline.forward_clear(example.pack_image(image), hom_params=example.build_params())
    with torch.no_grad():
        expected = example._model(example.normalize(image)[None])[0]
    torch.testing.assert_close(logits.real, expected)
    assert torch.all(logits.imag == 0)


@pytest.mark.parametrize("batch_size", [2, 4, 6])
def test_cifar10_w3wqg_batch_logits_are_each_images_alone(batch_size):
    """The paired classifier returns each image's Single logits in the original order."""
    from lattica_build.examples.advanced import cifar10_w3wqg, cifar10_w3wqg_batch, resnet20

    class Batch(cifar10_w3wqg_batch.Pipeline):
        BATCH = batch_size

    images = [resnet20.Pipeline.load_cifar_sample(i)[0] for i in range(batch_size)]
    batch, single = Batch(), cifar10_w3wqg.Pipeline()
    head = cifar10_w3wqg._head(single._load_model(), pairs=True).h_weight
    assert head.with_modswitch
    assert head.max_rotation_keys == 44
    out = batch.build_pipeline().forward_clear(torch.stack([batch.pack_image(x) for x in images]),
                                               hom_params=batch.build_params())
    pipeline, params = single.build_pipeline(), single.build_params()
    alone = torch.stack([pipeline.forward_clear(single.pack_image(x), hom_params=params) for x in images])
    torch.testing.assert_close(Batch.logits(out), alone.real)


@pytest.mark.parametrize("batch", [(), (2,), (4, 2)])
def test_mux_conv_output_shape_keeps_a_batch(batch):
    """Axes before the slots are a batch of maps, one ciphertext each: they pass through."""
    from lattica_build.operators.ml.h_mux_conv import HomMuxConv, MuxLayout

    conv = HomMuxConv((8, 4, 3, 3), (4, 4), stride=2, padding=1)
    in_slots, out_slots = MuxLayout(4, 4, 4).period, MuxLayout(8, *conv.output_hw).period
    output = conv.infer_output_shape(HomValue(tensor_shape=(*batch, in_slots), n_axis=-1), internal_n=4096)
    assert tuple(output.tensor_shape) == (*batch, out_slots)
    assert output.n_slots == out_slots


def test_mux_conv_rejects_slots_before_a_batch():
    from lattica_build.operators.ml.h_mux_conv import HomMuxConv, MuxLayout

    conv = HomMuxConv((8, 4, 3, 3), (4, 4), stride=2, padding=1)
    value = HomValue(tensor_shape=(MuxLayout(4, 4, 4).period, 2), n_axis=0)
    with pytest.raises(ValueError, match=r"mux conv needs the slots on the last axis; got \(64, 2\) with slots on axis 0"):
        conv.infer_output_shape(value, internal_n=4096)


def test_mux_conv_clear_keeps_the_gap():
    """With keep_gap a strided conv keeps the gap its stride opens: the output's rows are twice as far apart,
    the rows between empty, at the input's period; a conv after it takes that layout."""
    from lattica_build.operators.ml.h_mux_conv import HomMuxConv, MuxLayout

    generator = torch.Generator().manual_seed(0)
    x = torch.rand(4, 4, 4, generator=generator, dtype=torch.float64)
    weight1 = torch.rand(8, 4, 3, 3, generator=generator, dtype=torch.float64) - 0.5
    weight2 = torch.rand(8, 8, 3, 3, generator=generator, dtype=torch.float64) - 0.5
    strided = HomMuxConv((8, 4, 3, 3), (4, 4), stride=2, padding=1, keep_gap=True).set_data(weight1)
    after = HomMuxConv((8, 8, 3, 3), (2, 2), padding=1, row_gap=2, keep_gap=True).set_data(weight2)
    layout, spread = MuxLayout(4, 4, 4), MuxLayout(8, 2, 2, row_gap=2)
    assert spread.period == layout.period == 64
    assert strided.infer_output_shape(HomValue(tensor_shape=(64,), n_axis=-1), internal_n=4096).n_slots == 64

    y = strided(layout.pack(x))
    expected = torch.nn.functional.conv2d(x[None], weight1, stride=2, padding=1)
    torch.testing.assert_close(spread.unpack(y), expected[0])
    assert torch.count_nonzero(y) == expected.numel()
    torch.testing.assert_close(spread.unpack(after(y)), torch.nn.functional.conv2d(expected, weight2, padding=1)[0])


def test_mux_conv_keep_gap_needs_the_channels_to_grow_by_the_stride():
    from lattica_build.operators.ml.h_mux_conv import HomMuxConv

    with pytest.raises(ValueError, match=r"C_out must be stride \* C_in = 8, got 4"):
        HomMuxConv((4, 4, 3, 3), (4, 4), stride=2, padding=1, keep_gap=True)
    with pytest.raises(ValueError, match=r"keep_gap needs a square stride, got \(2, 1\)"):
        HomMuxConv((8, 4, 3, 3), (4, 4), stride=(2, 1), padding=1, keep_gap=True)


def test_mux_layout_pack_channels():
    """A per-channel vector lands at every pixel of its channel; the slots outside the map stay zero."""
    from lattica_build.operators.ml.h_mux_conv import MuxLayout

    layout = MuxLayout(3, 2, 3, 64)
    values = torch.tensor([2., 3., 5.], dtype=torch.float64)
    slots = layout.pack_channels(values)
    torch.testing.assert_close(layout.unpack(slots), values[:, None, None].expand(3, 2, 3))
    assert slots.sum() == values.sum() * 2 * 3


def test_mux_layout_packs_each_channel_at_its_slot():
    """Sides that are not powers of 2: the width pads to 8."""
    from lattica_build.operators.ml.h_mux_conv import MuxLayout

    x = torch.arange(1, 4 * 3 * 5 + 1, dtype=torch.float64).reshape(4, 3, 5)
    vec = MuxLayout(4, 3, 5, 128).pack(x)
    for c, i, j in itertools.product(range(4), range(3), range(5)):
        assert vec[(i * 8 + j) * 4 + c] == x[c, i, j]
    assert int((vec != 0).sum()) == x.numel()


def test_real_imag_clear_packs_two_values_and_takes_them_apart():
    x, y = torch.arange(8, dtype=torch.float64), torch.arange(8, dtype=torch.float64) / -4
    z = HomCombineRealImag()(torch.stack((x, y)))
    assert torch.equal(z, torch.complex(x, y))
    assert torch.equal(HomSplitRealImag()(z), 2 * torch.stack((x, y)))
    # the first axis with more than one entry: a leading 1 stays
    assert torch.equal(HomCombineRealImag()(torch.stack((x, y))[None]), z[None])
    with pytest.raises(ValueError, match="ahead of the slot values"):
        HomCombineRealImag().infer_output_shape(HomValue(tensor_shape=(1, 8), n_axis=1))
    # a slot axis of one value: an axis after it pairs
    assert HomCombineRealImag().infer_output_shape(HomValue(tensor_shape=(1, 4), n_axis=0)).tensor_shape == (1, 2)
    # an odd first axis: its halves pair up, the last entry of the first half stays real
    assert torch.equal(HomCombineRealImag()(torch.stack((x, y, -x))), torch.stack((torch.complex(x, -x), y + 0j)))


@pytest.mark.parametrize('stride', [1, 2])
def test_mux_conv_clear_convolves_both_halves_of_complex_slots(stride):
    """The weights are real, so two maps packed as the real and imaginary parts each get torch's conv2d."""
    from lattica_build.operators.ml.h_mux_conv import HomMuxConv, MuxLayout

    generator = torch.Generator().manual_seed(0)
    maps = torch.rand(2, 4, 4, 4, generator=generator, dtype=torch.float64)
    weight = torch.rand(8, 4, 3, 3, generator=generator, dtype=torch.float64) - 0.5
    conv = HomMuxConv((8, 4, 3, 3), (4, 4), stride=stride, padding=1).set_data(weight)
    layout, out_layout = MuxLayout(4, 4, 4), MuxLayout(8, 4 // stride, 4 // stride)
    packed = HomCombineRealImag()(torch.stack([layout.pack(image) for image in maps]))
    halves = HomSplitRealImag()(conv(packed))
    expected = torch.nn.functional.conv2d(maps, weight, stride=stride, padding=1)
    torch.testing.assert_close(out_layout.unpack(halves), 2 * expected)


@pytest.mark.parametrize("out_channels, kernel, stride, padding, pad, n_slots, shape, dense, groups", [
    (4, (3, 3), 1, 1, 1, 1024, (2, 1024), False, 1),      # the output map takes two ciphertexts
    (4, (5, 5), 1, 2, 2, 1024, (2, 1024), False, 1),      # a 5 x 5 kernel, on a layout with two zeros per row
    (3, (3, 3), 1, 1, 1, 1024, (2, 1024), False, 1),      # fewer channels than the output map holds
    (2, (3, 3), 1, 1, 1, 1024, (1024,), False, 1),        # the conv's channels fit the input's slots: one ciphertext
    (4, (3, 3), 1, 1, 1, 2048, (2048,), False, 1),        # the input at the map's size: one ciphertext
    (8, (3, 3), 2, 1, 1, 1024, (1024,), False, 1),        # stride 2, to half the resolution
    (4, (5, 3), 1, (2, 1), 1, 2048, (2048,), False, 1),   # a rectangular kernel
    (4, (3, 3), 1, 1, 1, 1024, (2, 1024), False, 2),      # two groups, each from 1 channel to 2
    (2, (3, 3), 1, 1, 1, 1024, (1024,), False, 2),        # depthwise
    (4, (3, 3), 1, 1, 1, 1024, (1024,), True, 1),         # dense maps: the output map fills one ciphertext
    (3, (5, 5), 1, 2, 1, 1024, (1024,), True, 1),         # dense maps, a 5 x 5 kernel and an unused channel
    (8, (3, 3), 2, 1, 1, 1024, (1024,), True, 1),         # dense maps, stride 2 to 1 phase, in 64-value slices
], ids=["two ciphertexts", "5 x 5", "unused channel", "fits the input's slots", "input at the map's size", "stride 2",
        "rectangular kernel", "two groups", "depthwise", "dense", "dense 5 x 5", "dense stride 2"])
def test_nj_conv_clear_gives_torchs_conv_in_the_output_layout(out_channels, kernel, stride, padding, pad, n_slots,
                                                              shape, dense, groups):
    """HomNjConv on a ciphertext whose first values hold a map in NjLayout gives torch's conv2d as the output map's
    values, in ciphertexts of the input's slot count. The map's channels beyond the conv's are zero."""
    from lattica_build.operators.ml.h_nj_conv import HomNjConv, NjLayout

    generator = torch.Generator().manual_seed(0)
    maps = torch.rand(2, 16, 16, generator=generator, dtype=torch.float64)
    weight = torch.rand(out_channels, 2 // groups, *kernel, generator=generator, dtype=torch.float64) - 0.5
    bias = torch.rand(out_channels, generator=generator, dtype=torch.float64)
    source = NjLayout(2, 2, pad, dense)
    values = torch.zeros(n_slots, dtype=torch.float64)
    values[:source.size] = source.pack(maps)
    op = HomNjConv(weight.shape, (16, 16), stride=stride, padding=padding, bias=True, pad=pad, dense=dense,
                   groups=groups).set_data(weight, bias)
    out = op(values)
    assert out.shape == shape
    assert op.infer_output_shape(HomValue(tensor_shape=(n_slots,)), internal_n=min(n_slots, 2048)).tensor_shape == shape
    expected = torch.nn.functional.conv2d(maps[None], weight, bias, stride=stride, padding=padding, groups=groups)[0]
    layout = NjLayout.of_size(out.numel(), expected.shape[-1] // 8, pad, dense)
    torch.testing.assert_close(layout.unpack(out.reshape(-1))[:out_channels], expected)
    assert torch.all(out.reshape(-1) == layout.pack(expected))


def test_convs_refuse_groups_that_do_not_divide_their_channels():
    from lattica_build.operators.ml.h_mux_conv import HomMuxConv

    with pytest.raises(ValueError, match="groups must be a positive int that divides 4 channels; got 3"):
        HomMuxConv((4, 1, 3, 3), (4, 4), padding=1, groups=3)
    with pytest.raises(ValueError, match="groups must be a positive int that divides 3 and 4 channels; got 3"):
        HomConv(3, 4, kernel_size=3, stride=1, padding=1, groups=3)


def test_nj_conv_refuses_two_ciphertexts_for_a_map_that_one_holds():
    from lattica_build.operators.ml.h_nj_conv import HomNjConv

    op = HomNjConv((4, 2, 3, 3), (16, 16), padding=1).set_data(torch.zeros(4, 2, 3, 3))
    with pytest.raises(ValueError, match="one ciphertext holds the output map's 2048 values"):
        op.infer_output_shape(HomValue(tensor_shape=(1024,)), internal_n=4096)
    with pytest.raises(ValueError, match="reads a map of 1024 values from 512"):
        op.infer_output_shape(HomValue(tensor_shape=(512,)), internal_n=4096)


@pytest.mark.parametrize("input_order", ["natural", "s1"])
@pytest.mark.parametrize("kernel, phases, pad", [(3, 2, 1), (5, 2, 1), (5, 1, 2)])
def test_fused_slots_to_coefs_clear_gives_each_tail_coefficient_encoded(input_order, kernel, phases, pad):
    """Two tails, a conv and a per-channel scale, on a map whose values off the image positions hold junk: each output
    is its tail's map, x + i y of its values, and the junk is left out. A 5 x 5 kernel reads one row and column beyond
    a sub-image at 2 phases and two at 1 phase, where the layout's pad is 2."""
    from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs
    from lattica_build.operators.ml.h_nj_conv import NjLayout, bit_reverse_slices

    generator = torch.Generator().manual_seed(0)
    layout, side = NjLayout(2, phases, pad), 8 * phases
    maps = torch.rand(2, side, side, generator=generator, dtype=torch.float64)
    weight = torch.rand(2, 2, kernel, kernel, generator=generator, dtype=torch.float64) - 0.5
    bias, scale = torch.rand(2, generator=generator, dtype=torch.float64), torch.tensor([2., -3.], dtype=torch.float64)
    values = layout.pack(maps) + (layout.pack(torch.ones(2, side, side, dtype=torch.float64)) == 0) * 7.0
    if input_order == "s1":
        values = bit_reverse_slices(values)
    tails = [{"kind": "conv", "stride": 1}, {"kind": "scale"}]
    op = HomFusedSlotsToCoefs(tails, (7,), input_order, 2 ** 28, phases, pad).set_data(weight, bias, scale)
    out = op(values.reshape(2, -1))
    assert out.shape == (2, layout.size // 2)
    assert torch.equal(op(values), out)   # the same map in one ciphertext
    expected = (torch.nn.functional.conv2d(maps[None], weight, bias, padding=kernel // 2)[0],
                maps * scale[:, None, None])
    for tail_out, tail_expected in zip(out, expected):
        torch.testing.assert_close(layout.unpack(torch.cat((tail_out.real, tail_out.imag))), tail_expected)
        assert torch.all(torch.cat((tail_out.real, tail_out.imag)) == layout.pack(tail_expected))


@pytest.mark.parametrize("out_channels, kernel, stride, shape, match", [
    (2, (5, 5), 1, (256,), "read at most the layout's pad"),
    (2, (2, 2), 1, (256,), "kernel must be square and odd"),
    (2, (5, 3), 1, (256,), "kernel must be square and odd"),
    (2, (3, 3), 2, (256,), "stride must divide"),
    (8, (3, 3), 1, (256,), "must fit the input map's 256 values"),
    (2, (3, 3), 1, (2, 128), "when the ring has n_slots slots"),
], ids=["kernel beyond the padding", "even kernel", "rectangular kernel", "stride", "output size", "two ciphertexts"])
def test_fused_conv_tail_refuses_what_the_layout_cannot_hold(out_channels, kernel, stride, shape, match):
    """On a map of 2 channels at 1 phase and pad 1, in a ring of 4096 slots, a conv tail is refused when its kernel
    reads more than one row or column beyond a sub-image, is even or is not square, when its stride does not divide
    the phases, and when its output map holds more than twice the input map's values. The map is refused as two
    ciphertexts, which a ring of 128 slots would take."""
    from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs

    op = HomFusedSlotsToCoefs([{"kind": "conv", "stride": stride}], (7,), "natural", 2 ** 28, 1).set_data(
        torch.zeros(out_channels, 2, *kernel), torch.zeros(out_channels))
    with pytest.raises(ValueError, match=match):
        op.infer_output_shape(HomValue(tensor_shape=shape), internal_n=4096)


@pytest.mark.parametrize("op_name", ["nj_conv", "slots_to_coefs", "bootstrap"])
def test_nj_ops_on_a_batch_give_each_entry_its_own_output(op_name):
    """An op on a batch of 3 maps: the output holds each map's own output at its batch index, between the output's
    own leading axes and its slots, in the shape infer_output_shape gives."""
    from lattica_build.operators.fhe.h_fused_bootstrap import HomFusedBootstrap
    from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs
    from lattica_build.operators.ml.h_nj_conv import HomNjConv, NjLayout

    generator = torch.Generator().manual_seed(0)
    conv = {"kind": "conv", "stride": 1}
    ring = NjLayout(2, 2).size   # the ring's slots: room for the map's values on one slot axis
    weight = torch.rand(2, 2, 3, 3, generator=generator, dtype=torch.float64) - 0.5
    bias = torch.rand(2, generator=generator, dtype=torch.float64)
    if op_name == "nj_conv":
        op, lead = HomNjConv(weight.shape, (16, 16), padding=1, bias=True, dense=True).set_data(weight, bias), 0
        maps = torch.rand(3, *NjLayout(2, 2, dense=True).slots_shape, generator=generator, dtype=torch.float64)
    elif op_name == "slots_to_coefs":
        # a padded map comes as its two parts, ahead of the batch, in a ring with as many slots as each part
        op = HomFusedSlotsToCoefs([conv, {"kind": "scale"}], (7,), "natural", 2 ** 28, 2).set_data(
            weight, bias, torch.tensor([2., -3.], dtype=torch.float64))
        maps, lead = torch.rand(3, *NjLayout(2, 2).slots_shape, generator=generator, dtype=torch.float64), 1
        ring = NjLayout(2, 2).slots_shape[-1]
    else:
        op = HomFusedBootstrap([], (4, 3), 1.5, 3, 2).set_data(torch.tensor([[0., 1.], [0., 1.]]))
        # coefficient-encoded: half the map's values, complex
        maps = torch.rand(3, NjLayout(2, 2).slots_shape[-1], generator=generator, dtype=torch.complex128)
        lead = 0
    batch = maps.movedim(0, lead)
    out = op(batch)
    inferred = op.infer_output_shape(HomValue(tensor_shape=tuple(batch.shape), n_axis=batch.dim() - 1,
                                              is_complex=batch.is_complex()), internal_n=ring)
    assert tuple(inferred.tensor_shape) == tuple(out.shape) and inferred.n_axis == out.dim() - 1
    n_out_lead = out.dim() - 2
    for entry in range(3):
        torch.testing.assert_close(out.select(n_out_lead, entry), op(maps[entry]))


@pytest.mark.parametrize("tails, s1_levels, match", [
    ([{"kind": "conv", "stride": 1}], (7, 0), "positive ints"),
    ([{"kind": "Conv", "stride": 1}], (4, 3), "kind must be 'conv' or 'scale'"),
    ([{"kind": "conv"}], (4, 3), "positive int stride"),
], ids=["empty level", "unknown kind", "no stride"])
def test_fused_slots_to_coefs_refuses_levels_and_tails_it_cannot_run(tails, s1_levels, match):
    from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs

    with pytest.raises(ValueError, match=match):
        HomFusedSlotsToCoefs(tails, s1_levels, "natural", 2 ** 28, 1)


def test_fused_slots_to_coefs_maps_hold_at_least_two_slices():
    """A padded map's two halves are whole slices: a tail of one channel at one phase outputs a map of two slices, 128
    slots, and an input map of one slice is refused. S1's levels must cover the 7 stages of the 128-value slices the
    tails read. A conv tail without its bias is refused, and so is a layout whose phases are not a power of two."""
    from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs
    from lattica_build.operators.ml.h_nj_conv import NjLayout

    op = HomFusedSlotsToCoefs([{"kind": "conv", "stride": 1}], (7,), "natural", 2 ** 28, 1)
    op.set_data(torch.zeros(1, 2, 3, 3), torch.zeros(1))
    assert op.infer_output_shape(HomValue(tensor_shape=(256,)), internal_n=4096).tensor_shape == (128,)
    with pytest.raises(ValueError, match="at least two slices"):
        op.infer_output_shape(HomValue(tensor_shape=(128,)), internal_n=4096)
    short = HomFusedSlotsToCoefs([{"kind": "conv", "stride": 1}], (4, 2), "natural", 2 ** 28, 1)
    short.set_data(torch.zeros(1, 2, 3, 3), torch.zeros(1))
    with pytest.raises(ValueError, match="sum to S1's 7 stages"):
        short.infer_output_shape(HomValue(tensor_shape=(256,)), internal_n=4096)
    op.set_data(torch.zeros(1, 2, 3, 3))
    with pytest.raises(ValueError, match="the tails take 2 tensors"):
        op.infer_output_shape(HomValue(tensor_shape=(256,)), internal_n=4096)
    with pytest.raises(ValueError, match="power of two"):
        NjLayout(1, 3)


@pytest.mark.parametrize("kernel, stride, phases", [(3, 2, 2), (5, 1, 1), (3, 1, 2)])
def test_fused_slots_to_coefs_guard_free_gives_slices_without_a_guard(kernel, stride, phases):
    """A conv tail in S1's basis gives each output slice's polynomial at S1's points, with what the conv moved onto
    the guard as the imaginary parts of its coefficients. With guard_free the coefficients are real; without it they
    are not."""
    from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs
    from lattica_build.operators.ml.h_nj_conv import NjLayout

    torch.manual_seed(0)
    channels = 2
    layout = NjLayout(channels, phases, dense=True)
    values = layout.pack(torch.randn(channels, layout.height, layout.width, dtype=torch.float64))
    weight = torch.randn(stride * channels, channels, kernel, kernel, dtype=torch.float64)
    size = NjLayout(stride * channels, phases // stride, dense=True).slice_size
    exponents = torch.tensor([pow(5, t, 4 * size) for t in range(size)], dtype=torch.float64)
    # powers[k, t] = z_t**k at S1's points z_t: a slice's values are its coefficients times powers
    powers = torch.exp(2j * math.pi * exponents / (4 * size))[None, :] ** torch.arange(size)[:, None]
    guard = {}
    for guard_free in (True, False):
        op = HomFusedSlotsToCoefs([{"kind": "conv", "stride": stride, "s1_basis": True}], (1,), "natural", 2 ** 30,
                                  phases, dense=True, guard_free=guard_free)
        op.set_data(weight, torch.zeros(stride * channels, dtype=torch.float64))
        coefficients = torch.linalg.solve(powers.T, op.forward_clear(values).reshape(-1, size).T)
        guard[guard_free] = coefficients.imag.abs().max()
    assert guard[True] < 1e-9 < 1e-3 < guard[False]


def test_fused_slots_to_coefs_clear_takes_fewer_channels_than_the_map_holds():
    """A map that holds 4 channels at 1 phase, with 3 in use: a conv tail from 3 channels to 3 and a scale tail of 3
    give maps of 4 channels each, the fourth zero."""
    from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs
    from lattica_build.operators.ml.h_nj_conv import NjLayout

    generator = torch.Generator().manual_seed(0)
    layout = NjLayout(4, 1)
    maps = torch.rand(3, 8, 8, generator=generator, dtype=torch.float64)
    weight = torch.rand(3, 3, 3, 3, generator=generator, dtype=torch.float64) - 0.5
    bias = torch.rand(3, generator=generator, dtype=torch.float64)
    scale = torch.tensor([2., -3., 5.], dtype=torch.float64)
    tails = [{"kind": "conv", "stride": 1}, {"kind": "scale"}]
    op = HomFusedSlotsToCoefs(tails, (7,), "natural", 2 ** 28, 1).set_data(weight, bias, scale)
    out = op(layout.pack(maps).reshape(2, -1))
    assert out.shape == (2, layout.size // 2)
    expected = (torch.nn.functional.conv2d(maps[None], weight, bias, padding=1)[0], maps * scale[:, None, None])
    for tail_out, tail_expected in zip(out, expected):
        assert torch.all(torch.cat((tail_out.real, tail_out.imag)) == layout.pack(tail_expected))


def test_fused_bootstrap_clear_runs_the_activation_on_evalmods_sine():
    """The activation per channel on t = s / bound, s = D sin(2 pi m / D) / (2 pi) for each value m: with a stride-2
    conv as the tail, the output is the conv of the activation's map; without tails, the activation's values in S1
    order. A target output scale is required with tails and refused without them."""
    from lattica_build.operators.fhe.h_fused_bootstrap import HomFusedBootstrap
    from lattica_build.operators.ml.h_nj_conv import NjLayout, bit_reverse_slices

    generator = torch.Generator().manual_seed(0)
    layout, bound, log_delta = NjLayout(2, 2), 1.5, 3
    maps = torch.rand(2, 16, 16, generator=generator, dtype=torch.float64) * 2 - 1
    values = layout.pack(maps)
    coefficient_encoded = torch.complex(*values.reshape(2, -1))
    activation = torch.tensor([[0., 1., 0.], [0., 0., 1.]], dtype=torch.float64)    # t and 2 t**2 - 1
    t = 8 * torch.sin(2 * torch.pi * maps / 8) / (2 * torch.pi) / bound
    activated = torch.stack((t[0], 2 * t[1] ** 2 - 1))
    weight = torch.rand(4, 2, 3, 3, generator=generator, dtype=torch.float64) - 0.5
    bias = torch.rand(4, generator=generator, dtype=torch.float64)
    tails = [{"kind": "conv", "stride": 2}]
    out = HomFusedBootstrap(tails, (4, 3), bound, log_delta, 2, 2 ** 28).set_data(activation, weight, bias)(
        coefficient_encoded)
    expected = torch.nn.functional.conv2d(activated[None], weight, bias, stride=2, padding=1)[0]
    torch.testing.assert_close(NjLayout(4, 1).unpack(torch.cat((out.real, out.imag))), expected)
    out = HomFusedBootstrap([], (4, 3), bound, log_delta, 2).set_data(activation)(coefficient_encoded)
    torch.testing.assert_close(out, bit_reverse_slices(layout.pack(activated)))
    # an activation for the first channel alone leaves the second zero
    out = HomFusedBootstrap([], (4, 3), bound, log_delta, 2).set_data(activation[:1])(coefficient_encoded)
    torch.testing.assert_close(out, bit_reverse_slices(layout.pack(activated[:1])))
    for tails, scale in (([], 2 ** 28), ([{"kind": "conv", "stride": 2}], None)):
        with pytest.raises(ValueError, match="target_output_scale with tails"):
            HomFusedBootstrap(tails, (4, 3), bound, log_delta, 2, scale)


# The phases, the stride, S1's stage counts, padded_tails and the kernel: a map in 128-value slices, with kernels of
# 3, 5 and 7; a map at 1 phase, in 64-value slices; a stride-2 tail to 1 phase, which reads the map in 64-value
# slices; padded tails.
@pytest.mark.parametrize("phases, stride, s1_levels, padded_tails, kernel",
                         [(4, 1, (4, 3), False, 3), (4, 1, (4, 3), False, 5), (4, 1, (4, 3), False, 7),
                          (1, 1, (3, 3), False, 3), (2, 2, (3, 3), False, 3), (4, 2, (4, 3), True, 3)])
def test_fused_bootstrap_clear_reads_a_dense_map_inside_its_slices(phases, stride, s1_levels, padded_tails, kernel):
    """A dense map with junk in the guard. A conv tail reads, for each kernel tap, the coefficient at the tap's row
    and column offsets inside the slice of the tap's phases, and zero outside the slice, in the slices of its output
    map's layout. With padded_tails, a stride-2 conv tail is torch's zero-padded conv2d, in the padded layout."""
    from lattica_build.operators.fhe.h_fused_bootstrap import HomFusedBootstrap
    from lattica_build.operators.ml.h_nj_conv import SUB, NjLayout

    generator = torch.Generator().manual_seed(0)
    side, bound, log_delta = SUB * phases, 1.5, 3
    maps = torch.rand(1, side, side, generator=generator, dtype=torch.float64) * 2 - 1
    values = NjLayout(1, phases, dense=True).pack(maps)
    coefficient_encoded = torch.complex(values, torch.rand(values.shape, generator=generator, dtype=torch.float64))
    activation = torch.tensor([[0., 1.]], dtype=torch.float64)                       # t
    activated = 8 * torch.sin(2 * torch.pi * maps / 8) / (2 * torch.pi) / bound
    weight = torch.rand(stride ** 2, 1, kernel, kernel, generator=generator, dtype=torch.float64) - 0.5
    bias = torch.rand(stride ** 2, generator=generator, dtype=torch.float64)
    reach = kernel // 2

    out = HomFusedBootstrap([{"kind": "conv", "stride": stride}], s1_levels, bound, log_delta, phases, 2 ** 28,
                            dense=True, padded_tails=padded_tails).set_data(activation, weight, bias)(
        coefficient_encoded)
    out_layout = NjLayout(stride ** 2, phases // stride, dense=not padded_tails)
    if padded_tails:
        expected = torch.nn.functional.conv2d(activated[None], weight, bias, stride=2, padding=reach)[0]
        torch.testing.assert_close(out_layout.unpack(torch.cat((out.real, out.imag))), expected)
        return
    assert torch.all(out.imag == 0)
    # the layout the tail reads the map in, with py rows of slices along y and `phases` along x
    size = out_layout.slice_size
    packed = NjLayout(1, phases, dense=True, slice_size=size).pack(activated)
    py = SUB * SUB * phases // size
    y, x = torch.meshgrid(torch.arange(side // stride), torch.arange(side // stride), indexing="ij")
    expected = bias[:, None, None].repeat(1, side // stride, side // stride)
    for dy, dx in itertools.product(range(-reach, reach + 1), repeat=2):
        iy, ix = stride * y + dy, stride * x + dx
        slice_index = (iy % py) * phases + ix % phases
        coefficient = (iy // py) * SUB + ix // phases
        inside = (coefficient >= 0) & (coefficient < size)
        read = packed[slice_index * size + coefficient.clamp(0, size - 1)]
        expected += weight[:, 0, dy + reach, dx + reach, None, None] * inside * read
    torch.testing.assert_close(out_layout.unpack(out.real), expected)


def test_real_imag_slot_types_select_each_bootstrap_from_its_input():
    pipeline = HomomorphicPipeline(
        hom=SequentialHomOp(Bootstrap(), HomCombineRealImag(), Bootstrap(), HomSplitRealImag(), Bootstrap()),
        input_shape=(2, 32), n_axis=-1)
    params = HomParams(preset=TOY_RING, full_q_list_precision=((60,),) * 4,
                       pt_scale=2**30, n_slots=32)
    artifact = pipeline.serialize(params)
    nodes = json.loads(artifact[0])['pipeline_sections']['hom']['child_ops']
    assert [node['output']['is_complex'] for node in nodes] == [False, True, True, False, False]
    x = torch.arange(64, dtype=torch.float64).reshape(2, 32) / 64
    torch.testing.assert_close(pipeline.forward_clear(x, artifact=artifact), 2 * x)


def test_combine_preserves_complex_inputs_in_trace_and_clear_execution():
    pipeline = HomomorphicPipeline(hom=HomCombineRealImag(), input_shape=(2, 8), input_is_complex=True)
    params = HomParams(preset=TOY_RING, full_q_list_precision=((60,),) * 4, pt_scale=2**30)
    artifact = pipeline.serialize(params)
    assert json.loads(artifact[0])['pipeline_sections']['hom']['output']['is_complex']
    real = torch.arange(16, dtype=torch.float64).reshape(2, 8)
    x = real + .5j * real.flip(-1)
    expected = x[0] + 1j * x[1]
    torch.testing.assert_close(pipeline.forward_clear(x, artifact=artifact), expected)
