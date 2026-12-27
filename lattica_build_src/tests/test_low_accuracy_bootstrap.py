"""Builder contract for the standalone low-accuracy CKKS refresh."""

import math

import pytest

from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.operators.arithmetic.h_const_mul import HomConstMul
from lattica_build.operators.composite.sequential import SequentialHomOp
from lattica_build.operators.fhe.h_bootstrap import Bootstrap
from lattica_build.operators.slots.h_sum_slots import HomSumSlots
from lattica_build.params.level_and_scale_tracing import ModulusChain
from lattica_build.params.params import HomParams


def _params(**changes):
    options = dict(n=32768, pt_scale=2**30, num_init_rows=0, low_accuracy_boot=True)
    return HomParams(**(options | changes))


@pytest.mark.parametrize("grid, expected_specials", [
    (None, 4),
    (((50,), (60, 30)), 4),
    (((60, 30), (60, 30), (30,)), 4),
    (((60, 30),) * 3, 3),
    (((52, 26),) * 3 + ((26,),), 3),
    (((60, 30),) * 4, 2),
])
def test_chain_and_round_trip(grid, expected_specials):
    params = _params(full_q_list_precision=grid)
    expected = ((52, 26),) * 3 if grid is None else grid
    levels = sum(map(len, expected))
    pipeline = HomomorphicPipeline(
        hom=SequentialHomOp(Bootstrap(), *[HomConstMul((1,)) for _ in range(levels)],
                            HomSumSlots(nb_cols=4096), Bootstrap()),
        input_shape=(16384,))
    pipeline.serialize(params)
    loaded = HomParams.from_dict(params.to_dict())
    boot = loaded.boot_params
    assert loaded.low_accuracy_boot and boot.low_accuracy and boot.lcr_first_cts
    assert loaded.full_q_list_precision == expected
    assert loaded.num_special_primes == expected_specials
    assert loaded.ghs_keyswtich_scale_precision == (61, 61, 61, 35)[:expected_specials]
    assert loaded.g_base_bits == sum(loaded.ghs_keyswtich_scale_precision)
    assert (boot.cosine_deg, boot.n_cosine_levels, boot.n_double_angle) == (12, 4, 4)
    assert (boot.q_base_precision, boot.eval_mod_scale, boot.stc_scale) == (53, 39, 23)
    remaining = list(map(len, boot.eval_mod_q_list_precision))
    for group in boot.cosine_rescale_rows + boot.double_angle_rows:
        for row in group:
            remaining[row] -= 1
    assert remaining == [0] * 5
    for slots in (4096, 8192, 16384):
        split = boot.dft_split(slots)
        assert sum(split) == slots.bit_length() - 1
        assert (1 << split[-1]) * (16384 // slots) == 64
    chain = ModulusChain(loaded)
    assert chain.factors_per_row == params.mod_chain.factors_per_row
    assert chain.get_init_rows(loaded) == chain.section_rows["boot_base"]
    assert sum(len(chain.factors_per_row[r]) for r in chain.section_rows["pipeline"]) == levels
    assert math.prod(p for row in chain.factors_per_row for p in row) <= 2**836


@pytest.mark.parametrize("changes, message", [
    ({"full_q_list_precision": ((63, 30),)}, "62 bits"),
    ({"low_accuracy_boot": False, "num_special_primes": 3, "full_q_list_precision": ((60,),)}, "65536"),
    ({"sk_hw": 512}, "1024"),
    ({"err_std": 0}, "3.19"),
    ({"n": 65536}, "32768"),
    ({"n_slots": 128}, "128"),
    ({"slim_boot": True}, "CtS-first"),
    ({"low_accuracy_boot": 1}, "bool"),
    ({"num_special_primes": 1}, "two to four special primes"),
])
def test_invalid_profile(changes, message):
    with pytest.raises(ValueError, match=message):
        HomomorphicPipeline(hom=Bootstrap(), input_shape=(128,)).serialize(_params(**changes))


def test_old_params_keep_standard_profile():
    params = HomParams(n=65536, pt_scale=2**30, full_q_list_precision=((60, 30),) * 5, num_special_primes=4)
    HomomorphicPipeline(hom=Bootstrap(), input_shape=(16384,)).serialize(params)
    data = params.to_dict()
    assert "low_accuracy_boot" not in data
    boot = HomParams.from_dict(data).boot_params
    assert not boot.low_accuracy and boot.q_base_precision == 53
    with pytest.raises(ValueError, match="65536"):
        HomParams.from_dict(data | {"n": 32768})


def test_validate_serialized_profile():
    params = _params()
    HomomorphicPipeline(hom=Bootstrap(), input_shape=(4096,)).serialize(params)
    data = params.to_dict()
    with pytest.raises(ValueError, match="32768"):
        HomParams.from_dict(data | {"n": 65536})
    with pytest.raises(ValueError, match="special primes"):
        HomParams.from_dict(data | {"ghs_keyswtich_scale_precision": (61,) * 4})


def test_incoming_scale_checked_at_each_bootstrap():
    pipeline = HomomorphicPipeline(hom=Bootstrap(target_output_scale=2**36), input_shape=(4096,))
    pipeline.serialize(_params(pt_scale=2**32))
    pipeline.serialize(_params(pt_scale=2**40, num_init_rows=1))
    with pytest.raises(ValueError, match="rescale prime"):
        pipeline.serialize(_params(pt_scale=2**32 + 1))
    # The second refresh has no spare prime after all six multiplications.
    pipeline = HomomorphicPipeline(
        hom=SequentialHomOp(Bootstrap(target_output_scale=2**36),
                            *[HomConstMul((1,)) for _ in range(6)], Bootstrap()),
        input_shape=(4096,))
    with pytest.raises(ValueError, match="rescale prime"):
        pipeline.serialize(_params())


def test_other_ring_sizes_without_bootstrap():
    params = HomParams(n=2**15, pt_scale=2**30, full_q_list_precision=((60, 30),), num_special_primes=2)
    HomomorphicPipeline(hom=HomConstMul((1,)), input_shape=(4096,)).serialize(params)
    assert not HomParams.from_dict(params.to_dict()).bootstrapping


def test_explicit_special_prime_count_is_preserved():
    params = _params(num_special_primes=3)
    pipeline = HomomorphicPipeline(hom=Bootstrap(), input_shape=(16384,))
    pipeline.serialize(params)
    assert HomParams.from_dict(params.to_dict()).num_special_primes == 3
    with pytest.raises(ValueError, match="836"):
        pipeline.serialize(_params(full_q_list_precision=((60, 30),) * 3, num_special_primes=4))


def test_chain_checks_actual_product():
    with pytest.raises(ValueError, match="836"):
        HomomorphicPipeline(hom=Bootstrap(), input_shape=(16384,)).serialize(
            _params(full_q_list_precision=((60, 30),) * 5))
