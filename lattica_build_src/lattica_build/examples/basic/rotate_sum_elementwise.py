from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.base_classes.pipeline_wrapper import PipelineWrapper
from lattica_build.operators.slots.h_rotate_sum_elementwise import HomRotateSumElementwise
from lattica_build.params.params import HomParams, SecurityPreset

PRESET = SecurityPreset.N13_UNIFORM_TERNARY
N_SLOTS = 2 ** (PRESET.log_n - 1)
ROTATIONS = (0, 1, -3, 1, N_SLOTS + 2)
INPUT_SHAPE = (len(ROTATIONS), 2 * N_SLOTS)


class Pipeline(PipelineWrapper):
    def build_pipeline(self) -> HomomorphicPipeline:
        return HomomorphicPipeline(
            hom=HomRotateSumElementwise(rotations=ROTATIONS),
            input_shape=INPUT_SHAPE,
        )

    def build_params(self) -> HomParams:
        return HomParams(
            preset=PRESET,
            full_q_list_precision=((61,), (61,)),
            pt_scale=2 ** 32,
        )
