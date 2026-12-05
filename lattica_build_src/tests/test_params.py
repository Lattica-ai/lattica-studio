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
from lattica_build.operators.fhe.h_fused_bootstrap import HomFusedBootstrap
from lattica_build.operators.polynomials.h_poly_eval import HomPolyEval
from lattica_build.operators.slots.h_sum_slots import HomSumSlots
from lattica_build.params.bootstrapping_params import MAX_LOG_QP_128, BootstrappingParams
from lattica_build.params.level_and_scale_tracing import ModulusChain, infer_optional_modswitch, init_active_rows_cols
from lattica_build.params.params import HomParams


def test_chain_serves_the_slot_counts_the_pipeline_bootstraps():
    """The input fills the ring's 2^15 slots; HomSumSlots(nb_cols=32) folds them to 32, which the bootstrap sees:
    the chain is built for 32."""
    pipeline = HomomorphicPipeline(hom=SequentialHomOp(HomSumSlots(nb_cols=32), Bootstrap()), input_shape=(2 ** 15,))
    params = HomParams(n=2 ** 16, full_q_list_precision=((60,),) * 4, pt_scale=2 ** 40, num_special_primes=7)
    pipeline.serialize(params)
    expected = BootstrappingParams.for_slot_counts(params.real_boot, params.slim_boot, {32}, n=params.n)
    loaded = HomParams.from_dict(params.to_dict())
    assert (loaded.boot_params.dft_levels, loaded.boot_params.cts_scale) == (expected.dft_levels, expected.cts_scale)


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
    plain = BootstrappingParams.for_slot_counts(True, False, slot_counts, n=n)
    boot = BootstrappingParams.for_slot_counts(True, False, slot_counts, n=n, special_bits=special_bits)
    assert boot.lcr_first_cts == lcr and not plain.lcr_first_cts
    assert len(boot.cts_q_list_precision) == len(plain.cts_q_list_precision) - int(lcr)
    params = HomParams(n=n, full_q_list_precision=((30,),) + ((60, 30),) * 3, pt_scale=2 ** 30, num_special_primes=3,
                       n_slots=min(slot_counts))
    params.boot_params = boot
    d = params.to_dict()
    assert d["boot_lcr_first_cts"] == lcr
    back = HomParams.from_dict({**d, "bootstrapping": True})
    assert back.boot_params.lcr_first_cts == lcr


@pytest.mark.parametrize("n, bootstrap, q_list, num_special_primes, sk_hw, expected", [
    (2 ** 16, True, ((60, 30),) * 5, 9, 0, 14),     # one digit takes up to (1683 + 61 + 8) // 122 = 14 special primes
    (2 ** 16, True, ((60, 30),) * 5, 15, 0, 15),    # never fewer than num_special_primes
    (2 ** 15, False, ((60,),) * 5, 3, 0, 6),        # 300 bits of q and 8 of headroom: 6 special primes hold them in one digit
    (2 ** 15, False, ((60,),) * 5, 3, 1024, 6),     # a sparse secret the bound holds for
    (2 ** 15, False, ((60,),) * 5, 3, 64, 3),       # a secret sparser than the bound holds for
    (2 ** 10, False, ((60,),) * 5, 3, 0, 3),        # no 128-bit bound known
], ids=["2^16", "more-special-primes", "short-chain", "sparse-secret", "too-sparse-secret", "no-bound"])
def test_chain_holds_the_special_primes_one_digit_can_take(n, bootstrap, q_list, num_special_primes, sk_hw, expected):
    """The chain's special primes: the most a key of one digit can have within MAX_LOG_QP_128, no more than its rows
    need, and at least num_special_primes. A chain without a bound that holds for its secret key has
    num_special_primes."""
    params = HomParams(n=n, full_q_list_precision=q_list, pt_scale=2 ** 30, num_special_primes=num_special_primes,
                       sk_hw=sk_hw)
    if bootstrap:
        params.boot_params = BootstrappingParams.for_slot_counts(True, False, {2 ** 15}, n=n, special_bits=9 * 61)
    assert len(ModulusChain(params).section_rows["special_primes"]) == expected


@pytest.mark.parametrize("q_list, num_special_primes, g_base_bits", [
    (((61,), (61,)), 1, 61),        # one special prime: a digit holds one 61-bit prime
    (((60, 30),) * 5, 9, 9 * 61 - 8),
], ids=["one-special-prime", "nine-special-primes"])
def test_digits_hold_a_prime_and_keep_their_headroom_below_p(q_list, num_special_primes, g_base_bits):
    """The digits stay DIGIT_HEADROOM_BITS below the special primes' product, unless that is less than one prime."""
    params = HomParams(n=2 ** 10, full_q_list_precision=q_list, pt_scale=2 ** 30, num_special_primes=num_special_primes)
    assert params.g_base_bits == g_base_bits


def test_lcr_chain_has_two_double_angle_words_and_stays_below_the_word_limit():
    """The REAL 2**15-slot level-conserving chain: the three double angles drop the primes of EvalMod's last two
    words (7 rows for 8 levels), and every row's modulus stays below 2**62 (WORD_LIMIT_BITS), the double angles' and
    the StC's two-prime 62-bit words included."""
    boot = BootstrappingParams.for_slot_counts(True, False, {2 ** 15}, n=2 ** 16, special_bits=9 * 61)
    params = HomParams(n=2 ** 16, full_q_list_precision=((60, 30),) * 5, pt_scale=2 ** 30, num_special_primes=9)
    params.boot_params = boot
    chain = ModulusChain(params)
    assert len(chain.section_rows["boot_eval"]) == 7
    assert all(math.prod(primes) < 2 ** 62 for primes in chain.factors_per_row)
    assert all(math.prod(chain.factors_per_row[row]) > 2 ** 61.9 for row in chain.section_rows["boot_stc"])


def test_low_precision_chain_fits_n_2_15_at_128_bits():
    """The "low" profile's chain for ResNet-20 at N = 2**15 (bootstraps at 2**12 to 2**14 slots, resnet20_n15's rows
    after them, 4 special primes of 57 bits) runs EvalMod on the profile's rows, its base word holds a 26-bit prime and
    q0 below 2**62, every key fits MAX_LOG_QP_128, and serialization keeps the profile and the special primes."""
    n = 2 ** 15
    boot = BootstrappingParams.for_slot_counts(True, False, {2 ** 12, 2 ** 13, 2 ** 14}, n=n, special_bits=4 * 57,
                                               precision="low")
    params = HomParams(n=n, full_q_list_precision=((52, 26), (52, 26)), pt_scale=2 ** 26, n_slots=2 ** 14,
                       num_special_primes=4, special_prime_bits=57, boot_precision="low")
    params.boot_params = boot
    assert boot.lcr_first_cts and boot.exit_scale_for(2 ** 12) == 40
    chain = ModulusChain(params)
    base = chain.factors_per_row[chain.section_rows["boot_base"][0]]
    assert [int(math.log2(p)) for p in base] == [26, 35] and math.prod(base) < 2 ** 62
    q_rows = [row for name, rows in chain.section_rows.items() if name != "special_primes" for row in rows]
    assert len(q_rows) == 12 and all(math.prod(chain.factors_per_row[row]) < 2 ** 62 for row in q_rows)
    special = chain.section_rows["special_primes"]
    log_qp = sum(math.log2(math.prod(chain.factors_per_row[row])) for row in q_rows + special[:4])
    assert log_qp <= MAX_LOG_QP_128[n]
    back = HomParams.from_dict({**params.to_dict(), "bootstrapping": True})
    assert back.boot_params.q_list_precision == boot.q_list_precision
    assert (back.num_special_primes, back.special_prime_bits) == (4, 57)


def test_nj_chain_fits_n_2_15_and_a_fused_bootstrap_lands_on_q0():
    """The "nj" profile's chain at N = 2**15 (bootstraps at 2**12 to 2**14 slots, one pipeline word of two 26-bit
    primes, 5 special primes of 57 bits): 9 words, 4 StC primes of 26 bits, a base word of a 26-bit prime and q0, every
    key within MAX_LOG_QP_128. A fresh input holding the StC rows and a fused bootstrap's activation, S1 and tails both
    have 7 levels: the bootstrap's output is on q0 alone, at its target scale."""
    n = 2 ** 15
    params = HomParams(n=n, full_q_list_precision=((52, 26),), pt_scale=2 ** 26, n_slots=2 ** 14, num_special_primes=5,
                       special_prime_bits=57, real_boot=False, boot_precision="nj", input_holds_stc_rows=True)
    params.boot_params = BootstrappingParams.for_slot_counts(False, False, {2 ** 12, 2 ** 13, 2 ** 14}, n=n,
                                                             special_bits=5 * 57, precision="nj")
    chain = params.mod_chain = ModulusChain(params)
    rows = chain.section_rows
    bits = {name: [round(math.log2(p)) for row in rows[name] for p in chain.factors_per_row[row]] for name in rows}
    assert bits["boot_stc"] == [26] * 4 and bits["boot_base"] == [26, 31]
    q_rows = [row for name in rows if name != "special_primes" for row in rows[name]]
    assert len(q_rows) == 9 and all(math.prod(chain.factors_per_row[row]) < 2 ** 62 for row in q_rows)
    log_qp = sum(math.log2(math.prod(chain.factors_per_row[row])) for row in q_rows + rows["special_primes"][:5])
    assert log_qp <= MAX_LOG_QP_128[n]
    _, cols = init_active_rows_cols(params)
    assert sum(map(sum, cols)) == 7 + 1
    q0 = HomValue(tensor_shape=(2 ** 14,), active_rows=rows["boot_base"], active_cols=[[0, 1]], pt_scale=2 ** 28)
    boot = HomFusedBootstrap(16, 4, [{"kind": "scale"}], (4, 3), 1.0, 3, 2 ** 28).set_data(
        torch.zeros(16, 15), torch.ones(16))
    out = boot.infer_output_level_and_scale(q0, hom_params=params)
    assert (out.active_rows, out.active_cols, out.pt_scale) == (rows["boot_base"], [[0, 1]], 2 ** 28)


def test_unknown_boot_precision_is_refused():
    with pytest.raises(ValueError, match="boot_precision must be one of"):
        HomParams(n=2 ** 15, full_q_list_precision=((60,),), pt_scale=2 ** 30, num_special_primes=3,
                  boot_precision="medium")


@pytest.mark.parametrize("slim_boot, q_list", [
    (False, ((60, 30),) * 3 + ((30,),)), (False, ((40,),) * 4), (True, ((40,),) * 4)],
    ids=["two_prime_rows", "one_prime_rows", "slim"])
def test_every_rescale_of_a_bootstrap_and_after_it_drops_the_leading_limb(slim_boot, q_list):
    """A ciphertext's limbs are its active rows in chain order. ModRaise raises to every row but the special primes;
    CtS, EvalMod and StC rescale within their own rows, then the pipeline's ops within any. SLIM's input holds the
    pipeline's rows, the StC's and q0, and the pipeline's ops, then the StC, consume theirs before ModRaise. Each
    drop is of the first active row, and each phase consumes exactly its sections' rows."""
    boot = BootstrappingParams.for_slot_counts(True, slim_boot, {2 ** 15}, n=2 ** 16)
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


def test_fresh_input_holding_the_stc_rows_leaves_out_the_double_angle_prime():
    """With input_holds_stc_rows, a fresh ciphertext of the "low" profile holds the StC words, and of the first StC word
    only its StC prime: the double-angle prime at the start of that word belongs to the bootstrap."""
    n = 2 ** 15
    params = HomParams(n=n, full_q_list_precision=((52, 26), (52, 26)), pt_scale=2 ** 26, n_slots=2 ** 14,
                       num_special_primes=4, special_prime_bits=57, boot_precision="low", input_holds_stc_rows=True)
    params.boot_params = BootstrappingParams.for_slot_counts(True, False, {2 ** 12, 2 ** 13, 2 ** 14}, n=n,
                                                             special_bits=4 * 57, precision="low")
    chain = params.mod_chain = ModulusChain(params)   # as the pipeline sets it
    rows, cols = init_active_rows_cols(params)
    first_stc = chain.section_rows["boot_stc"][0]
    assert first_stc in rows and params.boot_params.double_angle_stc_primes == 1
    assert cols[rows.index(first_stc)][:2] == [0, 1]
    assert cols[rows.index(chain.section_rows["pipeline"][0])][:2] == [1, 1]
