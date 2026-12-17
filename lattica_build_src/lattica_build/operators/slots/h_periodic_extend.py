"""See `operators/slots/README.md` for usage details."""

from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.slots.ring_utils import SlotOp, from_ring, input_layout, repeat_axis, to_ring
from lattica_build.serialization.hom_op_pb2 import HomOpType


class HomPeriodicExtend(SlotOp):
    """Repeats the input's period, its zero padding included, up to `length` values on the slot axis. The ciphertext
    already repeats the period, so only the traced shape changes: no key switch and no level.

    In a client section, the client repeats axis `dim` of the clear values instead.

    Args:
        length: A positive multiple of n_slots (in a client section, of the axis's size), at most the slots of the
            section's ring, which is the default.
        dim: The axis to repeat in a client section: required there, and not allowed in the homomorphic section.
    """

    OP_TYPE = HomOpType.PeriodicExtend

    def __init__(self, length: int | None = None, dim: int | None = None) -> None:
        super().__init__()
        self._length = length
        self.length = length
        self.dim = dim

    def infer_output_shape(self, input: HomValue, internal_n: int, **kwargs) -> HomValue:
        """The input's slot axis holds at most n_slots values, its period; the output's holds `length` values with
        the same period."""
        # Set on every trace, as the same op can be built for another ring. The serialized op holds the number.
        self.length = internal_n if self._length is None else self._length
        if input.n_axis is None:
            return self._infer_client_output_shape(input, internal_n)
        if self.dim is not None:
            raise ValueError(f"PeriodicExtend extends the slot axis in the homomorphic section, and takes no dim: got "
                             f"dim={self.dim}")
        values = input.tensor_shape[input.n_axis]
        if values > input.n_slots or self.length % input.n_slots or not 0 < self.length <= internal_n:
            raise ValueError(f"PeriodicExtend takes a slot axis of at most n_slots={input.n_slots} values and a "
                             f"length that is a positive multiple of n_slots, at most internal_n={internal_n}: got "
                             f"{values} values and length {self.length}")
        shape = list(input.tensor_shape)
        shape[input.n_axis] = self.length
        return input.make_copy(tensor_shape=tuple(shape))

    def _infer_client_output_shape(self, input: HomValue, internal_n: int) -> HomValue:
        """A client section's values have no slot axis (n_axis is None): axis `dim` is repeated."""
        if self.dim is None:
            raise ValueError("PeriodicExtend in a client section needs dim, the axis to repeat")
        shape = list(input.tensor_shape)
        values = shape[self.dim]
        if self.length % values or not 0 < self.length <= internal_n:
            raise ValueError(f"PeriodicExtend in a client section takes a length that is a positive multiple of the "
                             f"{values} values on axis {self.dim}, at most the {internal_n} slots of the client's "
                             f"ring: got length {self.length}")
        shape[self.dim] = self.length
        return input.make_copy(tensor_shape=tuple(shape))

    def forward_clear(self, input):
        value, internal_n = input_layout(self, input)
        if value.n_axis is None:
            return repeat_axis(input, self.length, self.dim)
        return from_ring(to_ring(input, value, internal_n), self.infer_output_shape(value, internal_n))
