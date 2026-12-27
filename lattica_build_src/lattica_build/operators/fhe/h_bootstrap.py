"""See `operators/fhe/README.md` for usage details."""

from typing import Optional

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.params.bootstrapping_params import fast26_prefix_target
from lattica_build.params.level_and_scale_tracing import init_levels_after_bootstrap
from lattica_build.serialization.hom_op_pb2 import HomOpType

class Bootstrap(HomOp):
    """Base bootstrap operator that refreshes ciphertext level budget.

    Args:
        target_output_scale: Optional output plaintext scale override.
            By default the output keeps the incoming scale. On the fast
            six-level grid the direct input limit is 2**32. Larger scales
            require one spare prime for normalization before the refresh.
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
        if hom_params.boot_params.fast26:
            fast26_prefix_target(input.pt_scale, sum(sum(cols) for cols in input.active_cols) > 1)
        res = init_levels_after_bootstrap(input, hom_params)
        return res.make_copy(
            pt_scale=(
                input.pt_scale
                if self.target_output_scale is None
                else self.target_output_scale
            )
        )
