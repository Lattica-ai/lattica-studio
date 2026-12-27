import json
import math

import numpy as np
import pytest

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.arithmetic.h_mul import HomMul
from lattica_build.operators.composite.sequential import SequentialHomOp
from lattica_build.operators.fhe.h_bootstrap import Bootstrap
from lattica_build.operators.fhe.h_mod_switch import HomModSwitch
from lattica_build.operators.fhe.h_ring_switch import HomRingSwitch
from lattica_build.operators.polynomials.h_poly_eval import HomPolyEval
from lattica_build.operators.slots.h_sum_slots import HomSumSlots
from lattica_build.params.bootstrapping_params import BootstrappingParams
from lattica_build.params.level_and_scale_tracing import ModulusChain, infer_optional_modswitch
from lattica_build.params.params import HomParams

# The tests on toy rings give the switch keys a size bound that no chain here reaches.
MAX_LOG_QP = 10 ** 4


def test_chain_serves_the_slot_counts_the_pipeline_bootstraps():
    """The input fills the ring's 2^15 slots; HomSumSlots(nb_cols=32) folds them to 32, which the bootstrap sees:
    the chain is built for 32."""
    pipeline = HomomorphicPipeline(hom=SequentialHomOp(HomSumSlots(nb_cols=32), Bootstrap()), input_shape=(2 ** 15,))
    params = HomParams(n=2 ** 16, full_q_list_precision=((60,),) * 4, pt_scale=2 ** 40, max_log_qp=1683)
    pipeline.serialize(params)
    expected = BootstrappingParams.for_slot_counts(params.slim_boot, {32}, n=params.n, hybrid=True)
    loaded = HomParams.from_dict(params.to_dict())
    assert (loaded.boot_params.dft_levels, loaded.boot_params.cts_scale) == (expected.dft_levels, expected.cts_scale)


def _full_ring_params(n_slots=None):
    return HomParams(n=2 ** 16, full_q_list_precision=((60, 30), (30,)), pt_scale=2 ** 30, sk_hw=1024,
                     n_slots=n_slots, max_log_qp=1683)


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
    params = HomParams(n=256, full_q_list_precision=((60,),) * 5, pt_scale=2 ** 30, n_slots=8, max_log_qp=MAX_LOG_QP)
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
    params = HomParams(n=2 ** 9, full_q_list_precision=((60, 30),) * 4, pt_scale=2 ** 30, n_slots=32, max_log_qp=MAX_LOG_QP)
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
    plain = BootstrappingParams.for_slot_counts(False, slot_counts, n=n, hybrid=False)
    boot = BootstrappingParams.for_slot_counts(False, slot_counts, n=n, hybrid=True)
    assert boot.lcr_first_cts == lcr and not plain.lcr_first_cts
    assert len(boot.cts_q_list_precision) == len(plain.cts_q_list_precision) - int(lcr)
    params = HomParams(n=n, full_q_list_precision=((30,),) + ((60, 30),) * 3, pt_scale=2 ** 30,
                       n_slots=min(slot_counts), max_log_qp=MAX_LOG_QP)
    params.boot_params = boot
    d = params.to_dict()
    assert d["boot_lcr_first_cts"] == lcr
    back = HomParams.from_dict({**d, "bootstrapping": True})
    assert back.boot_params.lcr_first_cts == lcr


def test_lcr_chain_has_two_double_angle_words_and_stays_below_the_word_limit():
    """The 2**15-slot level-conserving chain: the three double angles drop the primes of EvalMod's last two
    words (7 rows for 8 levels), and every row's modulus stays below 2**62 (WORD_LIMIT_BITS), the double angles' and
    the StC's two-prime 62-bit words included."""
    boot = BootstrappingParams.for_slot_counts(False, {2 ** 15}, n=2 ** 16, hybrid=True)
    params = HomParams(n=2 ** 16, full_q_list_precision=((60, 30),) * 5, pt_scale=2 ** 30, max_log_qp=1683)
    params.boot_params = boot
    chain = ModulusChain(params)
    assert len(chain.section_rows["boot_eval"]) == 7
    assert all(math.prod(primes) < 2 ** 62 for primes in chain.factors_per_row)
    assert all(math.prod(chain.factors_per_row[row]) > 2 ** 61.9 for row in chain.section_rows["boot_stc"])


def test_a_chain_row_wider_than_the_word_limit_is_refused():
    """A 63-bit row, two primes just above 2**31 and 2**32, has a modulus above the kernels' limit of 2**62."""
    params = HomParams(n=2 ** 14, full_q_list_precision=((63, 32),), pt_scale=2 ** 30, max_log_qp=402)
    with pytest.raises(ValueError, match="at most 62 bits"):
        ModulusChain(params)


@pytest.mark.parametrize("n, bootstrap, q_list, decomposition_type, max_log_qp, expected", [
    (2 ** 16, True, ((60, 30),) * 5, "hybrid", 1683, 14),   # one digit takes up to (1683 + 61) // 122 = 14
    (2 ** 15, False, ((60,),) * 5, "hybrid", 836, 5),       # 300 bits of q: 300 // 61 + 1 = 5 hold one digit
    (2 ** 15, False, ((60,),) * 10, "hybrid", 836, 7),      # 600 bits of q: the bound allows (836 + 61) // 122 = 7
    (2 ** 10, False, ((60,),) * 10, "hybrid", MAX_LOG_QP, 10),   # a bound out of reach: 600 // 61 + 1 = 10
    (2 ** 15, False, ((60,),) * 5, "bv", None, 0),
], ids=["2^16", "short-chain", "long-chain", "loose-bound", "bv"])
def test_chain_holds_the_special_primes_one_digit_can_take(n, bootstrap, q_list, decomposition_type, max_log_qp,
                                                           expected):
    """A hybrid chain's special primes: one per 61 bits of its rows plus one, which hold the whole chain in one digit,
    and no more than a key of one digit can have within max_log_qp. A BV chain has none."""
    params = HomParams(n=n, full_q_list_precision=q_list, pt_scale=2 ** 30, decomposition_type=decomposition_type,
                       max_log_qp=max_log_qp)
    if bootstrap:
        params.boot_params = BootstrappingParams.for_slot_counts(False, {2 ** 15}, n=n, hybrid=True)
    assert len(ModulusChain(params).section_rows["special_primes"]) == expected


@pytest.mark.parametrize("decomposition_type, max_log_qp, match", [
    ("hybrid", None, "max_log_qp must be an int"),     # hybrid keys need the user's bound
    ("bv", 300, "max_log_qp must be None"),            # BV keys have no special primes to bound
    ("hybrid", 300, "exceed max_log_qp=300"),          # 240 bits of q and one special prime are 301 bits
], ids=["hybrid-without", "bv-with", "chain-too-long"])
def test_max_log_qp_is_required_for_hybrid_and_holds_the_chain(decomposition_type, max_log_qp, match):
    """HomParams refuses a hybrid decomposition without max_log_qp and a BV one with it, and the chain refuses a
    bound that its rows and one special prime exceed."""
    with pytest.raises(ValueError, match=match):
        ModulusChain(HomParams(n=2 ** 10, full_q_list_precision=((60,),) * 4, pt_scale=2 ** 30,
                               decomposition_type=decomposition_type, max_log_qp=max_log_qp))


@pytest.mark.parametrize("slim_boot, q_list", [
    (False, ((60, 30),) * 3 + ((30,),)), (False, ((40,),) * 4), (True, ((40,),) * 4)],
    ids=["two_prime_rows", "one_prime_rows", "slim"])
def test_every_rescale_of_a_bootstrap_and_after_it_drops_the_leading_limb(slim_boot, q_list):
    """A ciphertext's limbs are its active rows in chain order. ModRaise raises to every row but the special primes;
    CtS, EvalMod and StC rescale within their own rows, then the pipeline's ops within any. SLIM's input holds the
    pipeline's rows, the StC's and q0, and the pipeline's ops, then the StC, consume theirs before ModRaise. Each
    drop is of the first active row, and each phase consumes exactly its sections' rows."""
    boot = BootstrappingParams.for_slot_counts(slim_boot, {2 ** 15}, n=2 ** 16, hybrid=True)
    params = HomParams.from_dict({**HomParams(n=2 ** 16, full_q_list_precision=q_list, pt_scale=2 ** 30,
                                              slim_boot=slim_boot, n_slots=2 ** 15, max_log_qp=1683).to_dict(),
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
