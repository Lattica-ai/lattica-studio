"""See `operators/slots/README.md` for usage details."""

import torch

from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.slots.ring_utils import SlotOp, input_layout
from lattica_build.serialization.hom_op_pb2 import HomOpType


class HomPeriodicExtend(SlotOp):
    """Lengthens the slot axis to `length` values by repeating its period: value j of the output is value
    j mod n_slots of the input's period, the period's zero padding included.

    The ciphertext already repeats the period over the ring, so only the traced shape changes: exact, with no key
    switch and no level.

    Args:
        length: Values on the output's slot axis: a positive multiple of the input's n_slots, at most the ring's
            slots. Left out, it is all the ring's slots.
    """

    OP_TYPE = HomOpType.PeriodicExtend

    def __init__(self, length: int | None = None) -> None:
        super().__init__()
        self._length = length
        self.length = length

    def infer_output_shape(self, input: HomValue, internal_n: int, **kwargs) -> HomValue:
        """The input's slot axis holds at most n_slots values, its period; the output's holds `length` values with
        the same period."""
        # Set on every trace, as the same op can be built for another ring. The serialized op holds the number.
        self.length = internal_n if self._length is None else self._length
        values = input.tensor_shape[input.n_axis]
        if values > input.n_slots or self.length % input.n_slots or not 0 < self.length <= internal_n:
            raise ValueError(f"PeriodicExtend takes a slot axis of at most n_slots={input.n_slots} values and a "
                             f"length that is a positive multiple of n_slots, at most internal_n={internal_n}: got "
                             f"{values} values and length {self.length}")
        shape = list(input.tensor_shape)
        shape[input.n_axis] = self.length
        return input.make_copy(tensor_shape=tuple(shape))

    def forward_clear(self, input):
        value, _ = input_layout(self, input)
        values = input.movedim(value.n_axis, -1)
        period = torch.nn.functional.pad(values, (0, value.n_slots - values.shape[-1]))
        repeats = period.repeat(*(1,) * (period.dim() - 1), self.length // value.n_slots)
        return repeats.movedim(-1, value.n_axis)
