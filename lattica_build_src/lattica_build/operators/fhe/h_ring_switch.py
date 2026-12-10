"""See `operators/fhe/README.md` for usage details."""

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.params.level_and_scale_tracing import init_levels_after_bootstrap
from lattica_build.serialization.hom_op_pb2 import HomOpType

# The input is encrypted under the 50-bit q_base modulus, and 2**11 is the
# smallest ring dimension that is secure for it.
DEFAULT_LOG_N_SUBRING = 11

class HomRingSwitch(HomOp):
    """Base ring-switch operator for subring-packed ciphertexts.

    Args:
        log_n_subring: Log dimension of the subring where the input ciphertext
            is encrypted. Defaults to the smallest secure subring, 2**11.
        target_output_scale: Optional output plaintext scale override.
    """

    OP_TYPE = HomOpType.RingSwitch

    def __init__(
        self,
        log_n_subring: int = DEFAULT_LOG_N_SUBRING,
        target_output_scale: int | None = None,
    ) -> None:
        super().__init__()
        self.log_n_subring = log_n_subring
        self.target_output_scale = target_output_scale

    def infer_output_shape(self, input: HomValue, **kwargs) -> HomValue:
        return input.make_copy()

    def infer_output_level_and_scale(
        self,
        input: HomValue,
        hom_params=None,
        **kwargs,
    ) -> HomValue:
        """Refresh level state after switch and optionally override the output pt-scale."""
        # The switch bootstraps the sub-ring ciphertext, so level consumption restarts
        # from the refreshed chain. The bootstrap targets target_output_scale, or the
        # input scale when it is None.
        return init_levels_after_bootstrap(input, hom_params, self.target_output_scale)
