"""See `operators/fhe/README.md` for usage details."""

from typing import Optional

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.params.level_and_scale_tracing import infer_bootstrap
from lattica_build.serialization.hom_op_pb2 import HomOpType

class Bootstrap(HomOp):
    """Base bootstrap operator that refreshes ciphertext level budget.

    HomParams.low_accuracy_boot selects the profile for every Bootstrap in the
    pipeline. False uses logN=16 (~16 bits), True uses logN=15 (~10 bits).
    The latter accepts scales through 2**32 directly. Larger input scales
    require a spare rescale prime before the refresh.

    Args:
        target_output_scale: Optional output plaintext scale override.
    """

    OP_TYPE = HomOpType.Bootstrap

    def __init__(
        self,
        target_output_scale: Optional[int] = None,
    ):
        super().__init__()
        self.target_output_scale = target_output_scale

    def infer_output_level_and_scale(
        self,
        input: HomValue,
        hom_params=None,
        **kwargs,
    ) -> HomValue:
        """Reset active rows/cols and optionally override the output pt-scale."""
        return infer_bootstrap(input, hom_params, self.target_output_scale)
