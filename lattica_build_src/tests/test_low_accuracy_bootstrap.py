"""Builder contract for the standalone low-accuracy CKKS refresh."""

import math

import pytest

from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.operators.arithmetic.h_const_mul import HomConstMul
from lattica_build.operators.composite.sequential import SequentialHomOp
from lattica_build.operators.fhe.h_bootstrap import Bootstrap
from lattica_build.operators.slots.h_sum_slots import HomSumSlots
from lattica_build.params.level_and_scale_tracing import ModulusChain
from lattica_build.params.params import HomParams, SecurityPreset


def _reload(params):
    from copy import copy
    from lattica_build.params.bootstrapping_params import BootstrappingParams
    data = params.to_dict()
    loaded = copy(params)
    loaded.boot_params = BootstrappingParams(
        data["slim_boot"], dft_levels=data["boot_dft_levels"], cts_scale=data["boot_cts_scale"],
        lcr_first_cts=data["boot_lcr_first_cts"], low_accuracy=data.get("low_accuracy_boot", False),
        stc_primes=data["boot_stc_primes"], pipeline_grid=data["full_q_list_precision"],
        pipeline_primes=sum(map(len, data["full_q_list_precision"])))
    return loaded


def _params(**changes):
    options = dict(preset=SecurityPreset.N15_HW1024, pt_scale=2**30, num_init_rows=0,
                   full_q_list_precision=((60, 30), (60, 30), (30,)),
                   low_accuracy_boot=True)
    return HomParams(**(options | changes))


@pytest.mark.parametrize("stc_primes, levels", [(3, 5), (None, 5), (None, 6), (2, 6)])
def test_chain_and_round_trip(stc_primes, levels):
    split_profile = stc_primes != 3
    grid = ((60, 30),) * 3 if levels == 6 else ((60, 30), (60, 30), (30,))
    params = _params(boot_stc_primes=stc_primes, full_q_list_precision=grid)
    pipeline = HomomorphicPipeline(
        hom=SequentialHomOp(Bootstrap(), *[HomConstMul((1,)) for _ in range(levels)],
                            HomSumSlots(nb_cols=4096), Bootstrap()),
        input_shape=(16384,))
    pipeline.serialize(params)
    loaded = _reload(params)
    boot = loaded.boot_params
    assert loaded.low_accuracy_boot and boot.low_accuracy and boot.lcr_first_cts
    assert boot.low_split == split_profile
    assert (boot.cosine_deg, boot.n_cosine_levels, boot.n_double_angle) == (12 if split_profile else 14, 4, 4)
    if split_profile:
        assert boot.cts_q_list_precision == ((62, 31),)
        assert boot.stc_q_list_precision == ((52, 26),)
        assert (boot.q_base_precision, boot.eval_mod_scale) == (57, 39)
        assert len(boot.eval_mod_q_list_precision) == (5 if levels == 6 else 6)
        if levels == 6:
            assert boot.cosine_rescale_rows == ((0, 1), (0,), (1,), (2,))
            remaining = list(map(len, boot.eval_mod_q_list_precision))
            for group in boot.cosine_rescale_rows + boot.double_angle_rows:
                for row in group:
                    remaining[row] -= 1
            assert remaining == [0] * 5
        else:
            assert boot.cosine_rescale_rows is None
        assert boot.stc_primes == 2
    for slots in (4096, 8192, 16384):
        split = boot.dft_split(slots)
        assert sum(split) == slots.bit_length() - 1
        cts = boot.cts_split(slots)
        assert sum(cts) == sum(split)
        assert (1 << cts[-1]) * (16384 // slots) == 64
    chain = ModulusChain(loaded)
    assert chain.factors_per_row == params.mod_chain.factors_per_row
    assert chain.get_init_rows(loaded) == chain.section_rows["boot_base"]
    assert sum(len(chain.factors_per_row[r]) for r in chain.section_rows["pipeline"]) == levels
    # Check the largest full-Q rotation basis, including the LCR primes.
    end = chain.section_rows["special_primes"][2 if split_profile else 1] + 1
    assert math.prod(p for row in chain.factors_per_row[:end] for p in row) <= 2**params.max_log_qp


@pytest.mark.parametrize("scale", [2**26, 2**30, 2**31, 2**32])
def test_fast_26_bit_chain(scale):
    grid = ((52, 26),) * 3
    params = _params(full_q_list_precision=grid, pt_scale=scale)
    pipeline = HomomorphicPipeline(
        hom=SequentialHomOp(Bootstrap(), *[HomConstMul((1,)) for _ in range(6)], Bootstrap()),
        input_shape=(16384,))
    pipeline.serialize(params)
    loaded = _reload(params)
    boot = loaded.boot_params
    assert loaded.pt_scale == scale
    assert boot.fast26 and boot.short_prefix and boot.low_split
    assert (boot.q_base_precision, boot.eval_mod_scale, boot.exit_scale_for(16384)) == (53, 39, 43)
    assert boot.stc_q_list_precision == ((46, 23),)
    assert len(boot.eval_mod_q_list_precision) == 5
    chain = ModulusChain(loaded)
    assert chain.factors_per_row == params.mod_chain.factors_per_row
    assert chain.special_prime_widths[:4] == (61, 61, 61, 35)
    end = chain.section_rows["special_primes"][3] + 1
    qp = math.prod(p for row in chain.factors_per_row[:end] for p in row)
    assert 834 < math.log2(qp) < 835


@pytest.mark.parametrize("changes, message", [
    ({"boot_stc_primes": 2, "pt_scale": 2**26}, "six 26-bit"),
    ({"boot_stc_primes": 2, "full_q_list_precision": ((52, 26),) * 2}, "six 26-bit"),
    ({"boot_stc_primes": 3, "full_q_list_precision": ((60, 30),) * 3}, "max_log_qp=851"),
    ({"boot_stc_primes": 2, "pt_scale": 2**31}, "five or six 30-bit"),
    ({"boot_stc_primes": 2, "full_q_list_precision": ((30,),)}, "five or six 30-bit"),
    ({"preset": SecurityPreset.N15_HW192}, "1024"),
    ({"preset": SecurityPreset.N16_HW1024}, "32768"),
    ({"n_slots": 128}, "128"),
    ({"slim_boot": True}, "CtS-first"),
    ({"low_accuracy_boot": 1}, "bool"),
    ({"low_precision_boot": True}, "standalone"),
])
def test_invalid_profile(changes, message):
    with pytest.raises(ValueError, match=message):
        HomomorphicPipeline(hom=Bootstrap(), input_shape=(128,)).serialize(_params(**changes))


def test_fast_input_limit_uses_current_scale_and_remaining_primes():
    def params(scale, rows=0):
        return _params(full_q_list_precision=((52, 26),) * 3, pt_scale=scale, num_init_rows=rows)

    refresh = Bootstrap(target_output_scale=2**30)
    with pytest.raises(ValueError, match="input scale exceeds"):
        HomomorphicPipeline(hom=refresh, input_shape=(16384,)).serialize(params(2**32 + 1))
    HomomorphicPipeline(hom=Bootstrap(target_output_scale=2**30), input_shape=(16384,)).serialize(
        params(2**40, rows=1))
    # A high output target is allowed. A later refresh still needs a spare prime.
    ops = [Bootstrap(target_output_scale=2**34), *[HomConstMul((1,)) for _ in range(6)], Bootstrap()]
    with pytest.raises(ValueError, match="input scale exceeds"):
        HomomorphicPipeline(hom=SequentialHomOp(*ops), input_shape=(16384,)).serialize(params(2**30))


def test_old_params_keep_standard_profile():
    params = _params(preset=SecurityPreset.N16_HW1024, low_accuracy_boot=False)
    HomomorphicPipeline(hom=Bootstrap(), input_shape=(16384,)).serialize(params)
    assert "low_accuracy_boot" not in params.to_dict()
    boot = _reload(params).boot_params
    assert not boot.low_accuracy and boot.q_base_precision == 53
