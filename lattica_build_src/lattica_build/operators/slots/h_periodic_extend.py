"""See `operators/slots/README.md` for usage details."""

import torch

from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.slots.ring_utils import SlotOp, input_layout
from lattica_build.serialization.hom_op_pb2 import HomOpType


def repeat_axis(x: torch.Tensor, length: int, dim: int) -> torch.Tensor:
    """`x` with axis `dim` repeated to `length` values, a multiple of the axis's size."""
    repeats = [1] * x.dim()
    repeats[dim] = length // x.shape[dim]
    return x.repeat(repeats)


class HomPeriodicExtend(SlotOp):
    """Lengthens the slot axis to `length` values by repeating its period: value j of the output is value
    j mod n_slots of the input's period, the period's zero padding included.

    The ciphertext already repeats the period over the ring, so only the traced shape changes: exact, with no key
    switch and no level.

    In client_pre and client_post the input is a clear tensor, with no slot axis and no padding: the client repeats
    the values of axis `dim`.

    Args:
        length: Values on the output's repeated axis: a positive multiple of the input's n_slots (in a client
            section, of the axis's size), at most the ring's slots. Left out, it is all the slots of the section's
            ring: in client_pre with a ring switch, the small ring's.
        dim: The axis to repeat in a client section, where it is required. The homomorphic section repeats the slot
            axis and takes no `dim`.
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
        value, _ = input_layout(self, input)
        if value.n_axis is None:
            return repeat_axis(input, self.length, self.dim)
        values = input.movedim(value.n_axis, -1)
        period = torch.nn.functional.pad(values, (0, value.n_slots - values.shape[-1]))
        return repeat_axis(period, self.length, -1).movedim(-1, value.n_axis)
