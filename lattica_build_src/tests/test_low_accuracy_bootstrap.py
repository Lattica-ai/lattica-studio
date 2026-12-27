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
    options = dict(n=32768, sk_hw=1024, pt_scale=2**30, num_init_rows=0,
                   full_q_list_precision=((60, 30), (60, 30), (30,)),
                   low_accuracy_boot=True)
    return HomParams(**(options | changes))


@pytest.mark.parametrize("split_profile", [False, True])
def test_chain_and_round_trip(split_profile):
    params = _params(boot_stc_primes=2 if split_profile else None)
    pipeline = HomomorphicPipeline(
        hom=SequentialHomOp(Bootstrap(), *[HomConstMul((1,)) for _ in range(5)],
                            HomSumSlots(nb_cols=4096), Bootstrap()),
        input_shape=(16384,))
    pipeline.serialize(params)
    loaded = HomParams.from_dict(params.to_dict())
    boot = loaded.boot_params
    assert loaded.low_accuracy_boot and boot.low_accuracy and boot.lcr_first_cts
    assert boot.low_split == split_profile
    assert (boot.cosine_deg, boot.n_cosine_levels, boot.n_double_angle) == (12 if split_profile else 14, 4, 4)
    if split_profile:
        assert boot.cts_q_list_precision == ((62, 31),)
        assert boot.stc_q_list_precision == ((52, 26),)
        assert (boot.q_base_precision, boot.eval_mod_scale) == (57, 39)
    for slots in (4096, 8192, 16384):
        split = boot.dft_split(slots)
        assert sum(split) == slots.bit_length() - 1
        cts = boot.cts_split(slots)
        assert sum(cts) == sum(split)
        assert (1 << cts[-1]) * (16384 // slots) == 64
    chain = ModulusChain(loaded)
    assert chain.factors_per_row == params.mod_chain.factors_per_row
    assert chain.get_init_rows(loaded) == chain.section_rows["boot_base"]
    assert sum(len(chain.factors_per_row[r]) for r in chain.section_rows["pipeline"]) == 5
    # The LCR key uses all of Q and the first two special primes.
    end = chain.section_rows["special_primes"][1] + 1
    assert math.prod(p for row in chain.factors_per_row[:end] for p in row) <= 2**836


@pytest.mark.parametrize("changes, message", [
    ({"full_q_list_precision": ((60, 30),) * 3}, "836"),
    ({"boot_stc_primes": 2, "pt_scale": 2**31}, "five 30-bit"),
    ({"boot_stc_primes": 2, "full_q_list_precision": ((30,),)}, "five 30-bit"),
    ({"sk_hw": 512}, "1024"),
    ({"err_std": 0}, "3.19"),
    ({"n": 65536}, "32768"),
    ({"n_slots": 128}, "128"),
    ({"slim_boot": True}, "CtS-first"),
    ({"low_accuracy_boot": 1}, "bool"),
    ({"low_precision_boot": True}, "standalone"),
])
def test_invalid_profile(changes, message):
    with pytest.raises(ValueError, match=message):
        HomomorphicPipeline(hom=Bootstrap(), input_shape=(128,)).serialize(_params(**changes))


def test_old_params_keep_standard_profile():
    params = _params(n=65536, low_accuracy_boot=False)
    HomomorphicPipeline(hom=Bootstrap(), input_shape=(16384,)).serialize(params)
    data = params.to_dict()
    data.pop("low_accuracy_boot", None)
    boot = HomParams.from_dict(data).boot_params
    assert not boot.low_accuracy and boot.q_base_precision == 53
