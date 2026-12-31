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
from lattica_build.operators.composite.sequential import SequentialHomOp
from lattica_build.operators.fhe.h_bootstrap import Bootstrap
from lattica_build.operators.fhe.h_fused_bootstrap import HomFusedBootstrap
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
from lattica_build.operators.polynomials.h_poly_eval_elementwise import HomPolyEvalElementwise, infer_elementwise
from lattica_build.operators.polynomials.h_poly_indicator import HomHermiteIndicator, HomPolyIndicator
from lattica_build.operators.polynomials.h_poly_threshold import HomPolyThreshold
from lattica_build.operators.polynomials.h_sign import HomSign
from lattica_build.operators.slots.h_expand import HomExpand
from lattica_build.operators.slots.h_running_sum import HomRunningSum
from lattica_build.operators.slots.h_sum_slots import HomSumSlots
from lattica_build.params.bootstrapping_params import BootstrappingParams
from lattica_build.params.level_and_scale_tracing import ModulusChain, infer_optional_modswitch, init_active_rows_cols
from lattica_build.params.params import HomParams, InsecureRing, SecurityPreset


def _toy_ring(log_n: int, sk_hw: int = 0) -> InsecureRing:
    """A toy ring whose size bound no chain here reaches."""
    return InsecureRing(log_n=log_n, sk_hw=sk_hw, max_log_qp=10 ** 4)


def _boot_params(params: HomParams, slot_counts, hybrid: bool = True) -> BootstrappingParams:
    """The bootstrap chain for_slot_counts gives these params' pipeline rows and bound."""
    return BootstrappingParams.for_slot_counts(
        params.slim_boot, slot_counts, n=params.n, hybrid=hybrid,
        full_q_list_precision=params.full_q_list_precision, max_log_qp=params.max_log_qp)


def test_chain_serves_the_slot_counts_the_pipeline_bootstraps():
    """The input fills the ring's 2^15 slots; HomSumSlots(nb_cols=32) folds them to 32, which the bootstrap sees:
    the chain is built for 32."""
    pipeline = HomomorphicPipeline(hom=SequentialHomOp(HomSumSlots(nb_cols=32), Bootstrap()), input_shape=(2 ** 15,))
    params = HomParams(preset=SecurityPreset.N16_UNIFORM_TERNARY, full_q_list_precision=((60,),) * 4, pt_scale=2 ** 40)
    pipeline.serialize(params)
    expected = _boot_params(params, {32})
    values = params.to_dict()
    assert (values["boot_dft_levels"], values["boot_cts_scale"]) == (expected.dft_levels, expected.cts_scale)


def _full_ring_params(n_slots=None):
    return HomParams(preset=SecurityPreset.N16_HW1024, full_q_list_precision=((60, 30), (30,)), pt_scale=2 ** 30,
                     n_slots=n_slots)


def test_default_n_slots_is_the_full_ring_the_input_is_encrypted_in():
    """The small ring's 2^10 slots with a ring switch, and the ring's 2^15 when the same params then serialize a
    pipeline without one."""
    params = _full_ring_params()
    HomomorphicPipeline(hom=HomRingSwitch(), input_shape=(32,)).serialize(params)
    assert (params.n_slots, params.ring_switch_params.n_slots) == (2 ** 10, 2 ** 10)
    HomomorphicPipeline(hom=HomModSwitch(), input_shape=(32,)).serialize(params)
    assert params.n_slots == 2 ** 15


def test_given_n_slots_larger_than_the_small_ring_raises():
    pipeline = HomomorphicPipeline(hom=HomRingSwitch(), input_shape=(32,))
    with pytest.raises(ValueError, match="n_slots=32768 is larger than the 1024 available slots"):
        pipeline.serialize(_full_ring_params(n_slots=2 ** 15))


def test_serialize_records_the_consumption_order_with_row_budgets():
    """The first polynomial may only rescale with rows 3 and 4: they are consumed first."""
    pipeline = HomomorphicPipeline(
        hom=SequentialHomOp(HomPolyEval(func=np.abs, degree=3, rows_budget=[3, 4]),
                            HomPolyEval(func=np.abs, degree=3)),
        input_shape=(8,))
    params = HomParams(preset=_toy_ring(8), full_q_list_precision=((60,),) * 5, pt_scale=2 ** 30, n_slots=8)
    pipeline.serialize(params)
    assert params.consumption_order[:2] == (3, 4)
    assert set(params.consumption_order) == {0, 1, 2, 3, 4}
    assert params.to_dict()["consumption_order"] == params.consumption_order


class _KeptSumTimesCustom(HomOp):
    """sum(x) kept in every slot (period 1), times the additional input z."""

    def __init__(self):
        super().__init__()
        self.keep, self.multiply = HomSumSlots(reduce_output=False), HomMul()

    def forward(self, x, z):
        return self.multiply(self.keep(x), z)


def _serialized_with_custom_input(custom_n_slots: dict) -> dict:
    """The graph of a pipeline on x (32 slots of a 256-slot ring) and an additional input z."""
    params = HomParams(preset=_toy_ring(9), full_q_list_precision=((60, 30),) * 4, pt_scale=2 ** 30, n_slots=32)
    pipeline = HomomorphicPipeline(hom=_KeptSumTimesCustom(), input_shape={'x': (32,), 'z': (32,)},
                                   custom_n_slots=custom_n_slots)
    return json.loads(pipeline.serialize(params)[0])


@pytest.mark.parametrize('custom_n_slots, expected', [({}, 256), ({'z': 32}, 32)], ids=['left_out', 'given'])
def test_custom_input_n_slots_is_an_int_from_serialization_on(custom_n_slots, expected):
    """Left out, z is on the full ring: in the serialized custom_n_slots and in the trace (the product's n_slots)."""
    graph = _serialized_with_custom_input(custom_n_slots)
    assert graph['custom_n_slots'] == {'z': expected}
    assert graph['pipeline_sections']['hom']['body_output']['n_slots'] == expected


@pytest.mark.parametrize("n, slot_counts, lcr", [
    (2 ** 16, {2 ** 15}, True),
    (2 ** 16, {2 ** 14, 2 ** 13, 2 ** 12}, True),     # sparse: 32 to 64 terms
    (2 ** 16, {2 ** 14, 2 ** 11}, False),             # 2**11: 32 diagonals x 16 trace rotations
    (2 ** 13, {2 ** 12, 2 ** 11}, False),             # few enough terms, but 2**11 has one DFT level fewer
], ids=["full", "sparse", "too-sparse", "mixed-depths"])
def test_lcr_first_cts_chain_drops_a_cts_prime_when_every_bootstrap_has_it(n, slot_counts, lcr):
    """for_slot_counts drops one CtS prime only if the decomposition is hybrid, every slot count's split has the
    chain's number of DFT levels, and every slot count's first CtS level has at most LCR_MAX_TERMS terms (its
    diagonals times the SubSum trace's rotations). to_dict carries the choice."""
    params = HomParams(preset=_toy_ring(n.bit_length() - 1), full_q_list_precision=((30,),) + ((60, 30),) * 3,
                       pt_scale=2 ** 30, n_slots=min(slot_counts))
    plain = _boot_params(params, slot_counts, hybrid=False)
    boot = _boot_params(params, slot_counts)
    assert boot.lcr_first_cts == lcr and not plain.lcr_first_cts
    assert len(boot.cts_q_list_precision) == len(plain.cts_q_list_precision) - int(lcr)
    params.boot_params = boot
    d = params.to_dict()
    assert d["boot_lcr_first_cts"] == lcr


@pytest.mark.parametrize("pipeline_rows, lcr, chain_bits", [(7, True, 1127), (10, False, 1385)],
                         ids=["keys-fit", "keys-too-wide"])
def test_pipeline_keeps_the_level_conserving_level_only_when_its_keys_fit(pipeline_rows, lcr, chain_bits):
    """The level-conserving level's keys hold the whole chain and 183 bits of special primes. Under N16_HW192's 1475
    bits they fit a 1127-bit chain. With ten pipeline rows that chain would have 1307 bits and its keys 1490, so the
    pipeline builds the regular chain, which fits with one special prime."""
    pipeline = HomomorphicPipeline(hom=Bootstrap(), input_shape=(2 ** 15,))
    params = HomParams(preset=SecurityPreset.N16_HW192, full_q_list_precision=((60,),) * pipeline_rows,
                       pt_scale=2 ** 40, n_slots=2 ** 15, num_init_rows=0)
    pipeline.serialize(params)
    assert params.boot_params.lcr_first_cts == lcr
    chain = params.mod_chain
    q_rows = [row for name, rows in chain.section_rows.items() if name != "special_primes" for row in rows]
    assert sum(chain.full_q_list[row][0] for row in q_rows) == chain_bits


def test_lcr_chain_has_two_double_angle_words_and_stays_below_the_word_limit():
    """The 2**15-slot level-conserving chain: the three double angles drop the primes of EvalMod's last two
    words (7 rows for 8 levels), and every row's modulus stays below 2**62 (WORD_LIMIT_BITS), the double angles' and
    the StC's two-prime 62-bit words included."""
    params = HomParams(preset=SecurityPreset.N16_UNIFORM_TERNARY, full_q_list_precision=((60, 30),) * 5,
                       pt_scale=2 ** 30)
    params.boot_params = _boot_params(params, {2 ** 15})
    chain = ModulusChain(params)
    assert len(chain.section_rows["boot_eval"]) == 7
    assert all(math.prod(primes) < 2 ** 62 for primes in chain.factors_per_row)
    assert all(math.prod(chain.factors_per_row[row]) > 2 ** 61.9 for row in chain.section_rows["boot_stc"])


def test_a_chain_row_wider_than_the_word_limit_is_refused():
    """A 63-bit row, two primes just above 2**31 and 2**32, has a modulus above the kernels' limit of 2**62."""
    params = HomParams(preset=SecurityPreset.N14_UNIFORM_TERNARY, full_q_list_precision=((63, 32),), pt_scale=2 ** 30)
    with pytest.raises(ValueError, match="at most 62 bits"):
        ModulusChain(params)


def test_low_precision_chain_fits_n_2_15_and_a_fused_bootstrap_lands_on_q0():
    """The low-precision chain at N = 2**15 (bootstraps at 2**12 to 2**14 slots, one pipeline word of two 26-bit
    primes, 5 special primes of 61 bits) keeps every word below 2**62. A fresh input holding the StC rows and a fused
    bootstrap's activation, S1 and tails both have 7 levels, for which the chain gets 4 StC primes (2 for a bootstrap of
    5 levels): the bootstrap's output is on q0 alone, at its target scale.
    A bootstrap of 3 levels, fewer than the 4 StC primes, leaves the first StC prime out: EvalMod ends at the second
    one's scale, and the output holds the pipeline's word and the base word. Serialization keeps the profile and the
    special primes. A rescale of the output on q0 alone is refused."""
    n = 2 ** 15
    params = HomParams(preset=SecurityPreset.N15_HW1024, full_q_list_precision=((52, 26),), pt_scale=2 ** 26, n_slots=2 ** 14,
                       low_precision_boot=True, input_holds_stc_rows=True)
    params.boot_params = BootstrappingParams.for_slot_counts(False, {2 ** 12, 2 ** 13, 2 ** 14}, n=n, hybrid=True,
                                                             full_q_list_precision=params.full_q_list_precision,
                                                             max_log_qp=params.max_log_qp, low_precision=True, fused_levels=7,
                                                             pipeline_primes=2)
    assert params.boot_params.stc_primes == 4
    assert BootstrappingParams.for_slot_counts(False, {2 ** 14}, n=n, hybrid=True, full_q_list_precision=params.full_q_list_precision, max_log_qp=params.max_log_qp, low_precision=True,
                                               fused_levels=5, pipeline_primes=2).stc_primes == 2
    chain = params.mod_chain = ModulusChain(params)
    rows = chain.section_rows
    q_rows = [row for name in rows if name != "special_primes" for row in rows[name]]
    assert all(math.prod(chain.factors_per_row[row]) < 2 ** 62 for row in q_rows)
    _, cols = init_active_rows_cols(params)
    assert sum(map(sum, cols)) == 7 + 1
    q0 = HomValue(tensor_shape=(2 ** 14,), active_rows=rows["boot_base"], active_cols=[[0, 1]], pt_scale=2 ** 28)
    boot = HomFusedBootstrap([{"kind": "scale"}], (4, 3), 1.0, 3, 4, 2 ** 28).set_data(
        torch.zeros(16, 15), torch.ones(16))
    out = boot.infer_output_level_and_scale(q0, hom_params=params)
    assert (out.active_rows, out.active_cols, out.pt_scale) == (rows["boot_base"], [[0, 1]], 2 ** 28)
    with pytest.raises(ValueError, match="no level left"):
        infer_optional_modswitch(params, out, True, None, None)
    out = HomFusedBootstrap([], (4, 3), 1.0, 3, 4).set_data(torch.zeros(16, 8)).infer_output_level_and_scale(
        q0, hom_params=params)
    assert (out.active_rows, out.pt_scale) == (rows["pipeline"] + rows["boot_base"],
                                               chain.factors_per_row[rows["boot_stc"][0]][1])
    assert params.to_dict()["boot_stc_primes"] == params.boot_params.stc_primes


def test_fresh_input_holds_the_last_eval_mod_primes_it_is_given():
    """input_eval_primes = 3: a fresh input holds EvalMod's last three primes besides the StC rows and q0: its last
    row of two primes, and the second prime of the row before, whose first prime the chain drops first."""
    n = 2 ** 15
    params = HomParams(preset=SecurityPreset.N15_HW1024, full_q_list_precision=((52, 26),), pt_scale=2 ** 26, n_slots=2 ** 14,
                       low_precision_boot=True, input_holds_stc_rows=True, input_eval_primes=3)
    params.boot_params = BootstrappingParams.for_slot_counts(False, {2 ** 14}, n=n, hybrid=True, full_q_list_precision=params.full_q_list_precision, max_log_qp=params.max_log_qp,
                                                             low_precision=True)
    chain = params.mod_chain = ModulusChain(params)
    rows = chain.section_rows
    expected = sorted([*rows["pipeline"], *rows["boot_stc"], *rows["boot_eval"][-2:], *rows["boot_base"]])
    active_rows, active_cols = init_active_rows_cols(params)
    assert active_rows == expected
    assert active_cols[expected.index(rows["boot_eval"][-2])][:2] == [0, 1]
    assert sum(map(sum, active_cols)) == sum(len(chain.full_q_list[row]) for row in expected) - 1


@pytest.mark.parametrize("t4, levels", [("one", 2), ("several", 3)])
def test_elementwise_quartic_with_one_t4_coefficient_takes_two_levels(t4, levels):
    """Degree-4 polynomials per element whose T_4 coefficient is one positive number for all take two levels; with
    T_4 coefficients that differ, ceil(log2(5)) = 3."""
    params = HomParams(preset=_toy_ring(10), full_q_list_precision=((60,),) * 6, pt_scale=2 ** 30)
    params.mod_chain = ModulusChain(params)
    coefs = torch.rand(4, 5, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    coefs[:, 4] = 0.3 if t4 == "one" else torch.linspace(0.1, 0.5, 4)
    rows, cols = init_active_rows_cols(params)
    value = HomValue(tensor_shape=(4,), active_rows=rows, active_cols=cols, pt_scale=2 ** 30)
    out = infer_elementwise(params, value, coefs, rows_budget=None)
    assert sum(map(sum, cols)) - sum(map(sum, out.active_cols)) == levels


def test_a_bootstrap_with_more_stc_levels_than_the_chain_has_stc_primes_is_refused():
    """Fused bootstraps of 5 levels give the StC section 2 primes. A plain bootstrap of 2**14 slots has 3 StC levels,
    one per DFT level, so that chain cannot run it."""
    n = 2 ** 15
    params = HomParams(preset=SecurityPreset.N15_HW1024, full_q_list_precision=((52, 26),), pt_scale=2 ** 26, n_slots=2 ** 14,
                       low_precision_boot=True)
    params.boot_params = BootstrappingParams.for_slot_counts(False, {2 ** 14}, n=n, hybrid=True, full_q_list_precision=params.full_q_list_precision, max_log_qp=params.max_log_qp,
                                                             low_precision=True, fused_levels=5, pipeline_primes=2)
    params.mod_chain = ModulusChain(params)
    with pytest.raises(ValueError, match="3 StC levels"):
        Bootstrap().infer_output_level_and_scale(HomValue(tensor_shape=(2 ** 14,), n_slots=2 ** 14), hom_params=params)


def test_fused_bootstrap_refuses_a_slim_bootstrap():
    params = HomParams(preset=SecurityPreset.N15_HW1024, full_q_list_precision=((52, 26),), pt_scale=2 ** 26, slim_boot=True)
    boot = HomFusedBootstrap([], (4, 3), 1.0, 3, 4).set_data(torch.zeros(16, 8))
    with pytest.raises(ValueError, match="needs slim_boot=False"):
        boot.infer_output_level_and_scale(HomValue(tensor_shape=(2 ** 14,)), hom_params=params)


@pytest.mark.parametrize("preset, bootstrap, q_list, decomposition_type, expected", [
    # one digit takes up to (1749 + 61) // 122 = 14
    (SecurityPreset.N16_UNIFORM_TERNARY, True, ((60, 30),) * 5, "hybrid", 14),
    # 300 bits of q: 300 // 61 + 1 = 5 hold one digit
    (SecurityPreset.N15_UNIFORM_TERNARY, False, ((60,),) * 5, "hybrid", 5),
    # 600 bits of q: the bound allows (868 + 61) // 122 = 7
    (SecurityPreset.N15_UNIFORM_TERNARY, False, ((60,),) * 10, "hybrid", 7),
    # a bound out of reach: 600 // 61 + 1 = 10
    (_toy_ring(10), False, ((60,),) * 10, "hybrid", 10),
    (SecurityPreset.N15_UNIFORM_TERNARY, False, ((60,),) * 5, "bv", 0),
], ids=["2^16", "short-chain", "long-chain", "loose-bound", "bv"])
def test_chain_holds_the_special_primes_one_digit_can_take(preset, bootstrap, q_list, decomposition_type, expected):
    """A hybrid chain's special primes: one per 61 bits of its rows plus one, which hold the whole chain in one digit,
    and no more than a key of one digit can have within the preset's max_log_qp. A BV chain has none."""
    params = HomParams(preset=preset, full_q_list_precision=q_list, pt_scale=2 ** 30,
                       decomposition_type=decomposition_type)
    if bootstrap:
        params.boot_params = _boot_params(params, {2 ** 15})
    assert len(ModulusChain(params).section_rows["special_primes"]) == expected


@pytest.mark.parametrize("decomposition_type, q_list", [
    ("hybrid", ((61,),) * 3),   # 183 bits of q and one special prime are 244 bits
    ("bv", ((60,),) * 4),       # no special primes: the 240 bits of q alone
], ids=["hybrid", "bv"])
def test_chain_longer_than_the_presets_max_log_qp_is_refused(decomposition_type, q_list):
    """The chain refuses a preset whose max_log_qp its rows, and with a hybrid decomposition one special prime,
    exceed."""
    params = HomParams(preset=SecurityPreset.N13_UNIFORM_TERNARY, full_q_list_precision=q_list, pt_scale=2 ** 30,
                       decomposition_type=decomposition_type)
    with pytest.raises(ValueError, match="exceed max_log_qp=214"):
        ModulusChain(params)


@pytest.mark.parametrize("rows", [((62,), (60,)), ((62,), (62,))])
def test_hybrid_chain_reserves_two_special_primes_for_a_62_bit_prime(rows):
    params = HomParams(preset=SecurityPreset.N13_UNIFORM_TERNARY, full_q_list_precision=rows, pt_scale=2 ** 30)
    with pytest.raises(ValueError, match="2 special primes.*exceed max_log_qp=214"):
        HomomorphicPipeline(hom=HomModSwitch(), input_shape=(32,)).serialize(params)


@pytest.mark.parametrize("rows", [((61,), (60,)), ((62, 31), (62, 31))])
def test_hybrid_chain_checks_individual_prime_widths_in_packed_rows(rows):
    params = HomParams(preset=SecurityPreset.N13_UNIFORM_TERNARY, full_q_list_precision=rows, pt_scale=2 ** 30)
    HomomorphicPipeline(hom=HomModSwitch(), input_shape=(32,)).serialize(params)


def test_hybrid_chain_accepts_exact_budget_for_two_special_primes():
    params = HomParams(preset=InsecureRing(log_n=13, max_log_qp=244),
                       full_q_list_precision=((62,), (60,)), pt_scale=2 ** 30)
    assert len(ModulusChain(params).section_rows["special_primes"]) == 2


def test_params_read_the_preset():
    """n, sk_hw and max_log_qp are the preset's and err_std is fixed, in the params and in the values to_dict
    writes."""
    params = HomParams(preset=SecurityPreset.N15_HW1024, full_q_list_precision=((60,),), pt_scale=2 ** 30)
    assert (params.n, params.sk_hw, params.max_log_qp, params.err_std) == (2 ** 15, 1024, 851, 3.2)
    values = params.to_dict()
    assert (values["n"], values["sk_hw"], values["max_log_qp"], values["err_std"]) == (2 ** 15, 1024, 851, 3.2)


@pytest.mark.parametrize("field", ["log_n", "sk_hw", "max_log_qp"])
def test_preset_fields_are_read_only(field):
    preset = SecurityPreset.N15_HW1024
    with pytest.raises(AttributeError):
        setattr(preset, field, getattr(preset, field))


def test_params_take_only_a_preset():
    with pytest.raises(ValueError, match="preset must be a SecurityPreset"):
        HomParams(preset=2 ** 13, full_q_list_precision=((60,),), pt_scale=2 ** 30)


@pytest.mark.parametrize("subring", [SecurityPreset.N15_HW1024, SecurityPreset.N16_HW1024])
def test_ring_switch_requires_a_smaller_input_ring(subring):
    params = HomParams(preset=SecurityPreset.N15_HW1024, full_q_list_precision=((60, 30),),
                       pt_scale=2 ** 30, n_slots=32)
    pipeline = HomomorphicPipeline(hom=HomRingSwitch(subring), input_shape=(32,))
    with pytest.raises(ValueError, match="smaller than the destination ring"):
        pipeline.serialize(params)


def test_ring_switch_small_ring_has_the_ring_switchs_preset():
    """The small ring's params take the preset given to HomRingSwitch, which refuses a ring size in its place."""
    params = _full_ring_params()
    HomomorphicPipeline(hom=HomRingSwitch(SecurityPreset.N12_UNIFORM_TERNARY), input_shape=(32,)).serialize(params)
    assert params.ring_switch_params.preset == SecurityPreset.N12_UNIFORM_TERNARY
    with pytest.raises(ValueError, match="subring_preset must be a SecurityPreset"):
        HomRingSwitch(12)


@pytest.mark.parametrize("slim_boot, q_list", [
    (False, ((60, 30),) * 3 + ((30,),)), (False, ((40,),) * 4), (True, ((40,),) * 4)],
    ids=["two_prime_rows", "one_prime_rows", "slim"])
def test_every_rescale_of_a_bootstrap_and_after_it_drops_the_leading_limb(slim_boot, q_list):
    """A ciphertext's limbs are its active rows in chain order. ModRaise raises to every row but the special primes;
    CtS, EvalMod and StC rescale within their own rows, then the pipeline's ops within any. SLIM's input holds the
    pipeline's rows, the StC's and q0, and the pipeline's ops, then the StC, consume theirs before ModRaise. Each
    drop is of the first active row, and each phase consumes exactly its sections' rows."""
    params = HomParams(preset=SecurityPreset.N16_UNIFORM_TERNARY, full_q_list_precision=q_list, pt_scale=2 ** 30,
                       slim_boot=slim_boot, n_slots=2 ** 15)
    boot = _boot_params(params, {2 ** 15})
    params.boot_params = BootstrappingParams(slim_boot, dft_levels=boot.dft_levels, cts_scale=boot.cts_scale,
                                             lcr_first_cts=False)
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
    hom_params = HomParams(**{'preset': _toy_ring(9), 'full_q_list_precision': ((60,),) * 8, 'pt_scale': 2 ** 30,
                              'n_slots': 32, **params})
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
    'expand': (lambda target: HomExpand(target_output_scale=target), (8,), {'n_slots': 8}),
    'running_sum': (lambda target: HomRunningSum(k=8, target_output_scale=target), (32,), {}),
    'ring_switch': (
        lambda target: HomRingSwitch(target_output_scale=target), (3, 32),
        {'preset': _toy_ring(13, sk_hw=1024), 'full_q_list_precision': ((60, 30),)}),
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


# Each case's constants are 11 bits below their scale without a target.
@pytest.mark.parametrize('build_op, input_shape, n_axis, input_scale', [
    (lambda: HomConstMul((32,), target_output_scale=2 ** 19).set_data(torch.rand(32)), (32,), None, 2 ** 30),
    # two levels of two masks share the target's factor, 2^44
    (lambda: HomRunningSum(k=16, stage_sizes=(2, 2, 2, 2), stages_per_level=2, target_output_scale=2 ** 6),
     (32,), None, 2 ** 50),
    # the input has the shape of `dims`, so the implementation kind is 'masks': two plaintexts share the scale-up
    (lambda: HomMatMul((4, 32), target_output_scale=2 ** 8).set_data(torch.rand(4, 32)), (4, 32), -1, 2 ** 30),
], ids=['const_mul', 'running_sum-two_levels_of_two_masks', 'mat_mul-masks'])
def test_target_output_scale_warns_on_a_precision_loss(build_op, input_shape, n_axis, input_scale):
    with pytest.warns(UserWarning, match=r"costs each of the op's constants 11\.0 bits"):
        _traced_hom_input_and_output(build_op(), input_shape, n_axis=n_axis, pt_scale=input_scale)


def test_target_output_scale_above_the_float_precision_is_traced_exactly():
    target = 2 ** 65 + 12345
    const_mul = HomConstMul((32,), target_output_scale=target).set_data(torch.rand(32))
    assert Decimal(_traced_hom_input_and_output(const_mul, (32,))[1]["pt_scale"]) == target


@pytest.mark.parametrize('build_op, match', [
    (lambda: HomConstMul((32,), pt_scale=2 ** 20), 'pt_scale=1048576 needs with_modswitch=False'),
    (lambda: HomConstMul((32,), with_modswitch=False, target_output_scale=TARGET_OUTPUT_SCALE),
     'target_output_scale=34359738368 needs with_modswitch=True'),
], ids=['pt_scale-with_modswitch', 'target_output_scale-without_modswitch'])
def test_constant_scale_rejects_the_other_modswitch_setting(build_op, match):
    with pytest.raises(ValueError, match=match):
        _traced_hom_input_and_output(build_op().set_data(torch.rand(32)), (32,))


def test_target_output_scale_rejects_an_op_that_multiplies_by_no_constant():
    """A running sum along another axis than the slot axis adds whole ciphertexts, with no mask."""
    running_sum = HomRunningSum(cumsum_axis=0, target_output_scale=TARGET_OUTPUT_SCALE)
    with pytest.raises(ValueError, match="multiplies by no constant"):
        _traced_hom_input_and_output(running_sum, (2, 32), n_axis=1)


@pytest.mark.parametrize("slim_boot", [False, True])
def test_portable_cosine_schedule(slim_boot):
    boot = BootstrappingParams(slim_boot, dft_levels=4, cts_scale=47)
    assert (boot.cosine_deg, boot.n_cosine_levels, boot.n_double_angle) == (26, 5, 3)
