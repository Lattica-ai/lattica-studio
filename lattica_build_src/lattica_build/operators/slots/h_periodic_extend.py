"""See `operators/slots/README.md` for usage details."""

from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.slots.ring_utils import SlotOp, from_ring, input_layout, repeat_axis, to_ring
from lattica_build.serialization.hom_op_pb2 import HomOpType


class HomPeriodicExtend(SlotOp):
    """Repeats the input's period, its zero padding included, up to `length` values on the slot axis. The ciphertext
    already repeats the period, so only the traced shape changes: no key switch and no level.

    In a client section, the client repeats axis `dim` of the clear values instead.

    Args:
        length: A positive multiple of n_slots (in a client section, of the axis's size). The default is the slots
            of the section's ring, which are also the most that the homomorphic section takes.
        dim: The axis to repeat in a client section: required there, and not allowed in the homomorphic section.
    """

    OP_TYPE = HomOpType.PeriodicExtend

    def __init__(self, length: int | None = None, dim: int | None = None) -> None:
        super().__init__()
        self._given_length = length
        self.length = length
        self.dim = dim

    def infer_output_shape(self, input: HomValue, internal_n: int, **kwargs) -> HomValue:
        self.length = internal_n if self._given_length is None else self._given_length
        in_client = input.n_axis is None
        if in_client == (self.dim is None):
            raise ValueError(f"PeriodicExtend needs dim in a client section, and takes none in hom: got dim={self.dim}")
        axis = self.dim if in_client else input.n_axis
        shape = list(input.tensor_shape)
        period = shape[axis] if in_client else input.n_slots
        # the ring bounds the length only in hom, where the values lie in its slots
        over_ring = not in_client and self.length > internal_n
        if shape[axis] > period or self.length % period or self.length <= 0 or over_ring:
            bound = "" if in_client else f", up to {internal_n}"
            raise ValueError(f"PeriodicExtend takes at most {period} values, the period, and a positive length that "
                             f"is a multiple of it{bound}: got {shape[axis]} values and length {self.length}")
        shape[axis] = self.length
        return input.make_copy(tensor_shape=tuple(shape))

    def forward_clear(self, input):
        value, internal_n = input_layout(self, input)
        if value.n_axis is None:
            return repeat_axis(input, self.length, self.dim)
        return from_ring(to_ring(input, value, internal_n), self.infer_output_shape(value, internal_n))
