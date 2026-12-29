from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.operators.shape.h_unsqueeze import HomUnsqueeze
from lattica_build.params.params import HomParams, SecurityPreset
INPUT_SHAPE = (1, 128, 512)
from lattica_build.base_classes.pipeline_wrapper import PipelineWrapper

class Pipeline(PipelineWrapper):

    def build_pipeline(self) -> HomomorphicPipeline:
        return HomomorphicPipeline(hom=HomUnsqueeze(2), input_shape=INPUT_SHAPE)

    def build_params(self) -> HomParams:
        return HomParams(
            preset=SecurityPreset.N13_UNIFORM_TERNARY,
            full_q_list_precision=((61,), (61,)),
            pt_scale=2 ** 32,
        )
