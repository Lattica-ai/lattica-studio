import json
import math
from decimal import Decimal

import numpy as np
import pytest
import torch

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline, PipeSec
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.arithmetic.h_const_mul import HomConstMul
from lattica_build.operators.arithmetic.h_mul import HomMul
from lattica_build.operators.comparison.h_compare import HomCompare
from lattica_build.operators.comparison.h_max import HomMax
from lattica_build.operators.comparison.h_min import HomMin
from lattica_build.operators.composite.sequential import SequentialHomOp
from lattica_build.operators.fhe.h_bootstrap import Bootstrap
from lattica_build.operators.fhe.h_mod_switch import HomModSwitch
from lattica_build.operators.fhe.h_ring_switch import HomRingSwitch
from lattica_build.operators.ml.h_avg_pool import HomAvgPool
from lattica_build.operators.ml.h_batch_norm import HomBatchNorm
from lattica_build.operators.ml.h_conv import HomConv, HomConvBnFused
from lattica_build.operators.ml.h_linear import HomLinear
from lattica_build.operators.ml.h_mat_mul import HomMatMul
from lattica_build.operators.ml.h_mux_conv import HomMuxConv, HomMuxConvBnFused
from lattica_build.operators.polynomials.h_poly_eval import HomPolyEval
from lattica_build.operators.polynomials.h_poly_eval_base import HomPolyEvalBase
from lattica_build.operators.polynomials.h_poly_eval_elementwise import HomPolyEvalElementwise
from lattica_build.operators.polynomials.h_poly_indicator import HomHermiteIndicator, HomPolyIndicator
from lattica_build.operators.polynomials.h_poly_threshold import HomPolyThreshold
from lattica_build.operators.polynomials.h_relu import HomReLU
from lattica_build.operators.polynomials.h_sign import HomSign
from lattica_build.operators.slots.h_expand import HomExpand
from lattica_build.operators.slots.h_running_sum import HomRunningSum
from lattica_build.operators.slots.h_sum_slots import HomSumSlots
from lattica_build.params.bootstrapping_params import BootstrappingParams
from lattica_build.params.level_and_scale_tracing import ModulusChain, infer_optional_modswitch
from lattica_build.params.params import HomParams


def test_chain_serves_the_slot_counts_the_pipeline_bootstraps():
    """The input fills the ring's 2^15 slots; HomSumSlots(nb_cols=32) folds them to 32, which the bootstrap sees:
    the chain is built for 32."""
    pipeline = HomomorphicPipeline(hom=SequentialHomOp(HomSumSlots(nb_cols=32), Bootstrap()), input_shape=(2 ** 15,))
    params = HomParams(n=2 ** 16, full_q_list_precision=((60,),) * 4, pt_scale=2 ** 40, num_special_primes=7)
    pipeline.serialize(params)
    expected = BootstrappingParams.for_slot_counts(params.slim_boot, {32}, n=params.n)
    loaded = HomParams.from_dict(params.to_dict())
    assert (loaded.boot_params.dft_levels, loaded.boot_params.cts_scale) == (expected.dft_levels, expected.cts_scale)


def _full_ring_params(n_slots=None):
    return HomParams(n=2 ** 16, full_q_list_precision=((60, 30), (30,)), pt_scale=2 ** 30, sk_hw=1024,
                     num_special_primes=6, n_slots=n_slots)


def test_default_n_slots_is_the_full_ring_the_input_is_encrypted_in():
    """The small ring's 2^10 slots with a ring switch, and the ring's 2^15 when the same params then serialize a
    pipeline without one."""
    params = _full_ring_params()
    HomomorphicPipeline(hom=HomRingSwitch(log_n_subring=11), input_shape=(32,)).serialize(params)
    assert (params.n_slots, params.ring_switch_params.n_slots) == (2 ** 10, 2 ** 10)
    HomomorphicPipeline(hom=HomModSwitch(), input_shape=(32,)).serialize(params)
    assert params.n_slots == 2 ** 15


def test_given_n_slots_larger_than_the_small_ring_raises():
    pipeline = HomomorphicPipeline(hom=HomRingSwitch(log_n_subring=11), input_shape=(32,))
    with pytest.raises(ValueError, match="n_slots=32768 is larger than the 1024 available slots"):
        pipeline.serialize(_full_ring_params(n_slots=2 ** 15))


def test_serialize_records_the_consumption_order_with_row_budgets():
    """The first polynomial may only rescale with rows 3 and 4: they are consumed first."""
    pipeline = HomomorphicPipeline(
        hom=SequentialHomOp(HomPolyEval(func=np.abs, degree=3, rows_budget=[3, 4]),
                            HomPolyEval(func=np.abs, degree=3)),
        input_shape=(8,))
    params = HomParams(n=256, full_q_list_precision=((60,),) * 5, pt_scale=2 ** 30, num_special_primes=3, n_slots=8)
    pipeline.serialize(params)
    assert params.consumption_order[:2] == (3, 4)
    assert set(params.consumption_order) == {0, 1, 2, 3, 4}
    assert HomParams.from_dict(params.to_dict()).consumption_order == params.consumption_order


class _KeptSumTimesCustom(HomOp):
    """sum(x) kept in every slot (period 1), times the additional input z."""

    def __init__(self):
        super().__init__()
        self.keep, self.multiply = HomSumSlots(reduce_output=False), HomMul()

    def forward(self, x, z):
        return self.multiply(self.keep(x), z)


def _serialized_with_custom_input(custom_n_slots: dict) -> dict:
    """The graph of a pipeline on x (32 slots of a 256-slot ring) and an additional input z."""
    params = HomParams(n=2 ** 9, full_q_list_precision=((60, 30),) * 4, pt_scale=2 ** 30, num_special_primes=1,
                       n_slots=32)
    pipeline = HomomorphicPipeline(hom=_KeptSumTimesCustom(), input_shape={'x': (32,), 'z': (32,)},
                                   custom_n_slots=custom_n_slots)
    return json.loads(pipeline.serialize(params)[0])


@pytest.mark.parametrize('custom_n_slots, expected', [({}, 256), ({'z': 32}, 32)], ids=['left_out', 'given'])
def test_custom_input_n_slots_is_an_int_from_serialization_on(custom_n_slots, expected):
    """Left out, z is on the full ring: in the serialized custom_n_slots and in the trace (the product's n_slots)."""
    graph = _serialized_with_custom_input(custom_n_slots)
    assert graph['custom_n_slots'] == {'z': expected}
    assert graph['pipeline_sections']['hom']['body_output']['n_slots'] == expected


@pytest.mark.parametrize("n, slot_counts, special_bits, lcr", [
    (2 ** 16, {2 ** 15}, 3 * 61, True),
    (2 ** 16, {2 ** 14, 2 ** 13, 2 ** 12}, 3 * 61, True),     # sparse: 32 to 64 terms
    (2 ** 16, {2 ** 14, 2 ** 11}, 3 * 61, False),             # 2**11: 32 diagonals x 16 trace rotations
    (2 ** 16, {2 ** 15}, 2 * 61, False),                      # two special primes: the keys' noise is too large
    (2 ** 13, {2 ** 12, 2 ** 11}, 3 * 61, False),             # few enough terms, but 2**11 has one DFT level fewer
], ids=["full", "sparse", "too-sparse", "two-special-primes", "mixed-depths"])
def test_lcr_first_cts_chain_drops_a_cts_prime_when_every_bootstrap_has_it(n, slot_counts, special_bits, lcr):
    """for_slot_counts drops one CtS prime only if the special primes are wide enough for the level-conserving first
    CtS level's keys, every slot count's split has the chain's number of DFT levels, and every slot count's first CtS
    level has at most LCR_MAX_TERMS terms (its diagonals times the SubSum trace's rotations). to_dict carries the
    choice."""
    plain = BootstrappingParams.for_slot_counts(False, slot_counts, n=n)
    boot = BootstrappingParams.for_slot_counts(False, slot_counts, n=n, special_bits=special_bits)
    assert boot.lcr_first_cts == lcr and not plain.lcr_first_cts
    assert len(boot.cts_q_list_precision) == len(plain.cts_q_list_precision) - int(lcr)
    params = HomParams(n=n, full_q_list_precision=((30,),) + ((60, 30),) * 3, pt_scale=2 ** 30, num_special_primes=3,
                       n_slots=min(slot_counts))
    params.boot_params = boot
    d = params.to_dict()
    assert d["boot_lcr_first_cts"] == lcr
    back = HomParams.from_dict({**d, "bootstrapping": True})
    assert back.boot_params.lcr_first_cts == lcr


def test_lcr_chain_has_two_double_angle_words_and_stays_below_the_word_limit():
    """The 2**15-slot level-conserving chain: the three double angles drop the primes of EvalMod's last two
    words (7 rows for 8 levels), and every row's modulus stays below 2**62 (WORD_LIMIT_BITS), the double angles' and
    the StC's two-prime 62-bit words included."""
    boot = BootstrappingParams.for_slot_counts(False, {2 ** 15}, n=2 ** 16, special_bits=9 * 61)
    params = HomParams(n=2 ** 16, full_q_list_precision=((60, 30),) * 5, pt_scale=2 ** 30, num_special_primes=9)
    params.boot_params = boot
    chain = ModulusChain(params)
    assert len(chain.section_rows["boot_eval"]) == 7
    assert all(math.prod(primes) < 2 ** 62 for primes in chain.factors_per_row)
    assert all(math.prod(chain.factors_per_row[row]) > 2 ** 61.9 for row in chain.section_rows["boot_stc"])


def test_a_chain_row_wider_than_the_word_limit_is_refused():
    """A 63-bit row, two primes just above 2**31 and 2**32, has a modulus above the kernels' limit of 2**62."""
    params = HomParams(n=2 ** 14, full_q_list_precision=((63, 32),), pt_scale=2 ** 30, num_special_primes=1)
    with pytest.raises(ValueError, match="at most 62 bits"):
        ModulusChain(params)


@pytest.mark.parametrize("slim_boot, q_list", [
    (False, ((60, 30),) * 3 + ((30,),)), (False, ((40,),) * 4), (True, ((40,),) * 4)],
    ids=["two_prime_rows", "one_prime_rows", "slim"])
def test_every_rescale_of_a_bootstrap_and_after_it_drops_the_leading_limb(slim_boot, q_list):
    """A ciphertext's limbs are its active rows in chain order. ModRaise raises to every row but the special primes;
    CtS, EvalMod and StC rescale within their own rows, then the pipeline's ops within any. SLIM's input holds the
    pipeline's rows, the StC's and q0, and the pipeline's ops, then the StC, consume theirs before ModRaise. Each
    drop is of the first active row, and each phase consumes exactly its sections' rows."""
    boot = BootstrappingParams.for_slot_counts(slim_boot, {2 ** 15}, n=2 ** 16)
    params = HomParams.from_dict({**HomParams(n=2 ** 16, full_q_list_precision=q_list, pt_scale=2 ** 30,
                                              num_special_primes=7, slim_boot=slim_boot, n_slots=2 ** 15).to_dict(),
                                  'bootstrapping': True, 'boot_dft_levels': boot.dft_levels,
                                  'boot_cts_scale': boot.cts_scale, 'boot_lcr_first_cts': False})
    mod_chain = params.mod_chain = ModulusChain(params)
    rows = mod_chain.section_rows
    raised = [row for name in rows if name != "special_primes" for row in rows[name]]
    phases = [(raised, ["boot_cts", "boot_eval", "boot_stc", "pipeline"])]
    if slim_boot:
        phases = [(mod_chain.get_init_rows(params), ["pipeline", "boot_stc"]),
                  (raised, ["boot_cts", "boot_eval", "pipeline"])]
    for start, sections in phases:
        value = HomValue(tensor_shape=(1,), active_rows=list(start),
                         active_cols=[mod_chain.full_active_cols[row].tolist() for row in start])
        for section in sections:
            budget = None if section == "pipeline" else rows[section]   # the pipeline's ops rescale within any row
            for _ in range(sum(len(mod_chain.full_q_list[row]) for row in rows[section])):
                first = value.active_rows[0]
                value = infer_optional_modswitch(params, value, True, budget, op_scale_up=None)
                assert mod_chain.drop_order[-1] == first
        assert value.active_rows == [row for row in start if not any(row in rows[s] for s in sections)]


TARGET_OUTPUT_SCALE = 2 ** 35


def _traced_hom_input_and_output(hom: HomOp, input_shape, n_axis=None, **params) -> tuple[dict, dict]:
    """Serialize a pipeline whose hom section is `hom`, on 32 slots of a 256-slot ring unless `params` say
    otherwise, and return the traced input and output of that section."""
    hom_params = HomParams(**{'n': 2 ** 9, 'full_q_list_precision': ((60,),) * 8, 'pt_scale': 2 ** 30,
                              'num_special_primes': 1, 'n_slots': 32, **params})
    pipeline = HomomorphicPipeline(hom=hom, input_shape=input_shape, n_axis=n_axis)
    section = json.loads(pipeline.serialize(hom_params)[0])["pipeline_sections"][PipeSec.HOM]
    return section["input_values"][0], section["output" if section["op"] is not None else "body_output"]


class _WithHalf(HomOp):
    """`op`, which takes two inputs, on x and x / 2."""

    def __init__(self, op):
        super().__init__()
        self.half = HomConstMul((1,)).set_data(torch.tensor([0.5]))
        self.op = op

    def forward(self, x):
        return self.op(x, self.half(x))


def _batch_norm(channels):
    """The mean, var, gamma and beta of a batch norm."""
    return [torch.rand(channels) + 0.5 for _ in range(4)]


# name: (the op built with a target_output_scale, the pipeline's input shape,
#        _traced_hom_input_and_output's other arguments)
OPS_WITH_TARGET_OUTPUT_SCALE = {
    'const_mul': (lambda target: HomConstMul((32,), target_output_scale=target).set_data(torch.rand(32)), (32,), {}),
    'mat_mul': (
        lambda target: HomMatMul((4, 32), target_output_scale=target).set_data(torch.rand(4, 32)), (32,), {}),
    'mat_mul-no_modswitch': (
        lambda target: HomMatMul((4, 32), with_modswitch=False, target_output_scale=target).set_data(
            torch.rand(4, 32)), (32,), {'pt_scale': 2 ** 10}),   # the matrix's scale is the target over the input's
    'linear': (
        lambda target: HomLinear((4, 32), target_output_scale=target).set_data(torch.rand(4, 32), torch.rand(4)),
        (32,), {}),
    'conv': (
        lambda target: HomConv(2, 2, 3, stride=1, padding=1, image_hw=(5, 5), target_output_scale=target).set_data(
            torch.rand(2, 2, 3, 3)), (2, 25), {'n_axis': -1}),
    'avg_pool': (lambda target: HomAvgPool(2, 2, 2, target_output_scale=target), (2, 16), {'n_axis': -1}),
    'batch_norm': (
        lambda target: HomBatchNorm((2, 1), target_output_scale=target).set_data(*_batch_norm(2)),
        (2, 25), {'n_axis': -1}),
    'conv_bn_fused': (
        lambda target: HomConvBnFused(
            2, 2, 3, stride=1, padding=1, image_hw=(5, 5), target_output_scale=target,
        ).set_data(torch.rand(2, 2, 3, 3), None, *_batch_norm(2)), (2, 25), {'n_axis': -1}),
    'mux_conv': (
        lambda target: HomMuxConv((8, 4, 3, 3), (4, 4), padding=1, target_output_scale=target).set_data(
            torch.rand(8, 4, 3, 3)), (64,), {'n_slots': 64}),
    'mux_conv_bn_fused': (
        lambda target: HomMuxConvBnFused((8, 4, 3, 3), (4, 4), padding=1, target_output_scale=target).set_data(
            torch.rand(8, 4, 3, 3), None, *_batch_norm(8)), (64,), {'n_slots': 64}),
    'poly_eval_base': (
        lambda target: HomPolyEvalBase(torch.tensor([0.2, -0.3, 0.5, 0.1]), target_output_scale=target), (32,), {}),
    'poly_eval': (lambda target: HomPolyEval(np.tanh, degree=3, target_output_scale=target), (32,), {}),
    'poly_eval_elementwise': (
        lambda target: HomPolyEvalElementwise((32, 4), target_output_scale=target).set_data(torch.rand(32, 4)),
        (32,), {}),
    'poly_indicator': (
        lambda target: HomPolyIndicator(degree=4, num_bins=4, target_output_scale=target), (32,), {}),
    'hermite_indicator': (lambda target: HomHermiteIndicator(num_bins=4, target_output_scale=target), (32,), {}),
    'poly_threshold': (
        lambda target: HomPolyThreshold(degree=3, margin=[-0.1, 0.1], variant='minimax', target_output_scale=target),
        (32,), {}),
    'sign': (lambda target: HomSign(target_output_scale=target), (32,), {'full_q_list_precision': ((60,),) * 20}),
    'compare': (
        lambda target: _WithHalf(HomCompare(target_output_scale=target)), (32,),
        {'full_q_list_precision': ((60,),) * 24}),
    'relu': (lambda target: HomReLU(target_output_scale=target), (32,), {'full_q_list_precision': ((60,),) * 24}),
    'min': (
        lambda target: _WithHalf(HomMin(target_output_scale=target)), (32,),
        {'full_q_list_precision': ((60,),) * 24}),
    'max': (
        lambda target: _WithHalf(HomMax(target_output_scale=target)), (32,),
        {'full_q_list_precision': ((60,),) * 24}),
    'expand': (lambda target: HomExpand(target_output_scale=target), (8,), {'n_slots': 8}),
    'running_sum': (lambda target: HomRunningSum(k=8, target_output_scale=target), (32,), {}),
    'ring_switch': (
        lambda target: HomRingSwitch(target_output_scale=target), (3, 32),
        {'n': 2 ** 13, 'full_q_list_precision': ((60, 30),), 'sk_hw': 1024, 'num_special_primes': 6}),
}


@pytest.mark.parametrize('name', list(OPS_WITH_TARGET_OUTPUT_SCALE))
def test_target_output_scale_is_the_traced_scale_at_the_same_level(name):
    """With a target_output_scale, the op's traced output has that pt_scale, which is neither its input's nor the
    one it has without a target, at the active rows and cols it has without one."""
    build_op, input_shape, params = OPS_WITH_TARGET_OUTPUT_SCALE[name]
    (_, default), (traced_input, targeted) = (
        _traced_hom_input_and_output(build_op(target), input_shape, **params)
        for target in (None, TARGET_OUTPUT_SCALE))
    assert Decimal(targeted["pt_scale"]) == TARGET_OUTPUT_SCALE
    assert TARGET_OUTPUT_SCALE not in (Decimal(traced_input["pt_scale"]), Decimal(default["pt_scale"]))
    assert (targeted["active_rows"], targeted["active_cols"]) == (default["active_rows"], default["active_cols"])


class _ReLUOfCustomAfterItsFirstOccurrence(HomOp):
    """relu(z) of the additional input z, whose first occurrence is in a sum two levels below the input x."""

    def __init__(self, target_output_scale):
        super().__init__()
        self.drop_1, self.drop_2 = (HomConstMul((32,)).set_data(torch.rand(32)) for _ in range(2))
        self.relu = HomReLU(target_output_scale=target_output_scale)

    def forward(self, x, z):
        z_first = self.drop_2(self.drop_1(x)) + z
        return self.relu(z) + z_first


def test_relu_target_output_scale_on_a_custom_input_that_already_occurred():
    """z is at the level of its first occurrence, and the ReLU's output is at the target from there. The final sum
    is at the scale of the ReLU's output, its lower operand."""
    params = HomParams(n=2 ** 9, full_q_list_precision=((60,),) * 26, pt_scale=2 ** 30, num_special_primes=1,
                       n_slots=32)
    pipeline = HomomorphicPipeline(hom=_ReLUOfCustomAfterItsFirstOccurrence(TARGET_OUTPUT_SCALE),
                                   input_shape={'x': (32,), 'z': (32,)}, custom_n_slots={'z': 32})
    section = json.loads(pipeline.serialize(params)[0])['pipeline_sections'][PipeSec.HOM]
    assert Decimal(section['body_output']['pt_scale']) == TARGET_OUTPUT_SCALE


@pytest.mark.parametrize('with_modswitch, target, input_scale, constant_bits', [
    (False, 2 ** 35, 2 ** 30, '5.0'),   # the target over the input's scale
    (True, 2 ** 4, 2 ** 50, '14.0'),    # times the dropped 60-bit prime
], ids=['without_modswitch', 'with_modswitch'])
def test_target_output_scale_rejects_a_constant_scale_below_the_minimum(with_modswitch, target, input_scale,
                                                                        constant_bits):
    const_mul = HomConstMul((32,), with_modswitch=with_modswitch, target_output_scale=target).set_data(torch.rand(32))
    with pytest.raises(ValueError, match=rf"constants at a scale of 2\^{constant_bits}, below the minimum 2\^15"):
        _traced_hom_input_and_output(const_mul, (32,), pt_scale=input_scale)


def _running_sum_with_two_masks_per_level(target_output_scale):
    return HomRunningSum(k=16, stage_sizes=(2, 2, 2, 2), stages_per_level=2, target_output_scale=target_output_scale)


def test_target_output_scale_checks_each_mask_of_a_level():
    """Two masks share the last level's scale-up, 2^28 here: each one is at 2^14."""
    with pytest.raises(ValueError, match=r"constants at a scale of 2\^14.0, below the minimum 2\^15"):
        _traced_hom_input_and_output(_running_sum_with_two_masks_per_level(2 ** 18), (32,), pt_scale=2 ** 50)


def test_target_output_scale_accepts_two_masks_on_a_30_bit_prime():
    """A target equal to the input's pt_scale leaves each mask at the scale it has without a target, 2^15."""
    output = _traced_hom_input_and_output(
        _running_sum_with_two_masks_per_level(2 ** 30), (32,), full_q_list_precision=((30,),) * 8)[1]
    assert Decimal(output["pt_scale"]) == 2 ** 30


def test_target_output_scale_above_the_float_precision_is_traced_exactly():
    target = 2 ** 65 + 12345
    const_mul = HomConstMul((32,), target_output_scale=target).set_data(torch.rand(32))
    assert Decimal(_traced_hom_input_and_output(const_mul, (32,))[1]["pt_scale"]) == target


def test_target_output_scale_rejects_a_scale_up_of_the_constant():
    """pt_scale and target_output_scale each set the constant's scale."""
    const_mul = HomConstMul((32,), pt_scale=2 ** 20, target_output_scale=TARGET_OUTPUT_SCALE).set_data(torch.rand(32))
    with pytest.raises(ValueError, match="each one sets the constant's scale"):
        _traced_hom_input_and_output(const_mul, (32,))


@pytest.mark.parametrize('hom, input_shape, n_axis', [
    (HomRunningSum(cumsum_axis=0, target_output_scale=TARGET_OUTPUT_SCALE), (2, 32), 1),
    (HomPolyEvalBase(torch.tensor([0.5]), target_output_scale=TARGET_OUTPUT_SCALE), (32,), None),
], ids=['running_sum-along_another_axis', 'poly_eval-degree_0'])
def test_target_output_scale_rejects_an_op_that_multiplies_by_no_constant(hom, input_shape, n_axis):
    with pytest.raises(ValueError, match="multiplies by no constant"):
        _traced_hom_input_and_output(hom, input_shape, n_axis=n_axis)
