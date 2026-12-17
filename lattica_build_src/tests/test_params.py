import json
import math

import numpy as np
import pytest
import torch

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.arithmetic.h_mul import HomMul
from lattica_build.operators.composite.sequential import SequentialHomOp
from lattica_build.operators.fhe.h_bootstrap import Bootstrap
from lattica_build.operators.fhe.h_mod_switch import HomModSwitch
from lattica_build.operators.fhe.h_ring_switch import HomRingSwitch
from lattica_build.operators.ml.h_mat_mul import HomMatMul
from lattica_build.operators.polynomials.h_poly_eval import HomPolyEval
from lattica_build.operators.polynomials.h_square import HomSquare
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


@pytest.mark.parametrize('with_modswitch', [True, False])
def test_mat_mul_square_traces_and_computes_as_mat_mul_then_square(with_modswitch):
    """HomMatMul(square=True) gives the output (shape, levels, scale) and the clear result of a HomMatMul followed by
    a HomSquare, its sums kept at their level and the optional modswitch after the square."""
    weight = torch.rand(3, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) - 0.5
    x = torch.rand(16, 1, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(1))

    def traced(hom):
        params = HomParams(n=2 ** 9, full_q_list_precision=((60,),) * 4, pt_scale=2 ** 30, num_special_primes=1,
                           n_slots=16)
        pipeline = HomomorphicPipeline(hom=hom, input_shape=tuple(x.shape), n_axis=0)
        output = json.loads(pipeline.serialize(params)[0])['pipeline_sections']['hom']['body_output']
        return {k: v for k, v in output.items() if k != 'id'}, pipeline.forward_clear(x, hom_params=params)

    fused = traced(SequentialHomOp(HomMatMul((3, 5), with_modswitch=with_modswitch, square=True).set_data(weight)))
    unfused = traced(SequentialHomOp(HomMatMul((3, 5), with_modswitch=False).set_data(weight),
                                     HomSquare(with_modswitch=with_modswitch)))
    assert fused[0] == unfused[0]
    torch.testing.assert_close(fused[1], unfused[1])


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
