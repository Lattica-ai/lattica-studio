"""See `operators/fhe/README.md` for usage details."""

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.params.level_and_scale_tracing import infer_bootstrap
from lattica_build.params.params import InsecureRing, SecurityPreset
from lattica_build.serialization.hom_op_pb2 import HomOpType


class HomRingSwitch(HomOp):
    """Base ring-switch operator for subring-packed ciphertexts.

    Args:
        subring_preset: The preset of the subring where the input ciphertext is encrypted. Defaults to
            N11_UNIFORM_TERNARY, the smallest that holds the modulus the input is encrypted under.
        target_output_scale: Optional output plaintext scale override.
    """

    OP_TYPE = HomOpType.RingSwitch

    def __init__(
        self,
        subring_preset: SecurityPreset | InsecureRing = SecurityPreset.N11_UNIFORM_TERNARY,
        target_output_scale: int | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(subring_preset, (SecurityPreset, InsecureRing)):
            raise ValueError(f"subring_preset must be a SecurityPreset; got {subring_preset!r}.")
        # The serialized attributes hold the subring's log dimension, not the preset.
        self._subring_preset = subring_preset
        self.log_n_subring = subring_preset.log_n
        self.target_output_scale = target_output_scale

    @property
    def subring_preset(self) -> SecurityPreset | InsecureRing:
        return self._subring_preset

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
        return infer_bootstrap(input, hom_params, self.target_output_scale)
