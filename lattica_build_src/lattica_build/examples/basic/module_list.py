import torch
from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.arithmetic.h_const_add import HomConstAdd
from lattica_build.operators.composite.module_list import ModuleListHomOp
from lattica_build.params.params import HomParams, SecurityPreset
INPUT_SHAPE = (8, 16)
NUM_OPS = 3

class OpListBlock(HomOp):

    def __init__(self) -> None:
        super().__init__()
        self.ops = ModuleListHomOp([HomConstAdd(dims=INPUT_SHAPE) for _ in range(NUM_OPS)])

    def forward(self, x: HomValue) -> HomValue:
        for op in self.ops:
            x = op(x)
        return x
from lattica_build.base_classes.pipeline_wrapper import PipelineWrapper

class Pipeline(PipelineWrapper):

    def build_pipeline(self) -> HomomorphicPipeline:
        pipeline = HomomorphicPipeline(hom=OpListBlock(), input_shape=INPUT_SHAPE)
        generator = torch.Generator().manual_seed(0)
        for index in range(NUM_OPS):
            pipeline.set_data(f'ops.{index}', torch.rand(INPUT_SHAPE, generator=generator))
        return pipeline

    def build_params(self) -> HomParams:
        return HomParams(
            preset=SecurityPreset.N13_UNIFORM_TERNARY,
            full_q_list_precision=((61,), (61,)),
            pt_scale=2 ** 32,
        )
