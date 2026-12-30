from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.operators.slots.h_rotate_sum import HomRotateSum
from lattica_build.params.params import HomParams, SecurityPreset
INPUT_SHAPE = (128,)
ROTATIONS = [2, 4, 8]
from lattica_build.base_classes.pipeline_wrapper import PipelineWrapper

class Pipeline(PipelineWrapper):

    def build_pipeline(self) -> HomomorphicPipeline:
        return HomomorphicPipeline(
            hom=HomRotateSum(rotations=ROTATIONS, perform_sum=True),
            input_shape=INPUT_SHAPE,
        )

    def build_params(self) -> HomParams:
        return HomParams(
            preset=SecurityPreset.N13_UNIFORM_TERNARY,
            full_q_list_precision=((61,), (61,)),
            pt_scale=2 ** 32,
            n_slots=INPUT_SHAPE[0],
        )
