from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.operators.slots.h_expand import HomExpand
from lattica_build.params.params import HomParams, SecurityPreset
K = 8
EXPAND_AXIS = 1
STAGE_SIZES = [2, 4]
STAGES_PER_LEVEL = 2
from lattica_build.base_classes.pipeline_wrapper import PipelineWrapper

class Pipeline(PipelineWrapper):

    def build_pipeline(self) -> HomomorphicPipeline:
        return HomomorphicPipeline(
            hom=HomExpand(EXPAND_AXIS, STAGE_SIZES, STAGES_PER_LEVEL),
            input_shape=(K,),
        )

    def build_params(self) -> HomParams:
        return HomParams(
            preset=SecurityPreset.N13_UNIFORM_TERNARY,
            full_q_list_precision=((60,), (60,)),
            pt_scale=2 ** 30,
            n_slots=K,
        )
