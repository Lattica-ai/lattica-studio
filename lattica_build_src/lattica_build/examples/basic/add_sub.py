import torch
from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.arithmetic.h_add import HomAdd
from lattica_build.operators.arithmetic.h_sub import HomSub
from lattica_build.params.params import HomParams, SecurityPreset
INPUT_SHAPE_A = (17, 1, 128)
INPUT_SHAPE_B = (1, 42, 128)

class AddSubBlock(HomOp):

    def __init__(self) -> None:
        super().__init__()
        self.add = HomAdd()
        self.sub = HomSub()

    def forward(self, x: HomValue, y: HomValue) -> HomValue:
        return self.sub(self.add(x, x), y)
from lattica_build.base_classes.pipeline_wrapper import PipelineWrapper

class Pipeline(PipelineWrapper):

    def build_pipeline(self) -> HomomorphicPipeline:
        return HomomorphicPipeline(
            hom=AddSubBlock(),
            input_shape={"x": INPUT_SHAPE_A, "y": INPUT_SHAPE_B},
        )

    def build_params(self) -> HomParams:
        return HomParams(
            preset=SecurityPreset.N13_UNIFORM_TERNARY,
            full_q_list_precision=((61,), (61,)),
            pt_scale=2 ** 32,
        )

    def _set_custom_data(self) -> None:
        self.custom_data = {"y": torch.rand(INPUT_SHAPE_B)}
