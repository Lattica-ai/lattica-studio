"""See `operators/fhe/README.md` for usage details."""

import torch
import torch.nn.functional as functional

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.ml.h_nj_conv import NjLayout, bit_reverse_slices
from lattica_build.params.level_and_scale_tracing import infer_modswitch_by_num_levels
from lattica_build.serialization.hom_op_pb2 import HomOpType


class HomFusedSlotsToCoefs(HomOp):
    """A bootstrap's SlotsToCoefs (StC) with the next linear layers inside, on a map's values in slots: each linear
    layer, a tail, gets its own output, its map coefficient-encoded, as the next bootstrap takes it. A tail is
    {"kind": "conv", "out_channels", "kernel", "stride"} (zero padding kernel // 2) or {"kind": "scale"} (channel c
    times scale[c]). S1, the StC's first log2(SLICE) stages, acts inside each slice and runs once for all the tails.

    Input: the 2 n_slots values of a map in NjLayout(in_channels, in_phases), as (2, n_slots), in input_order
    "natural" or "s1"; the values off the image positions are ignored. data: per tail, in order, a conv's weight
    [out_channels, in_channels, kernel, kernel] and bias [out_channels], or a scale's [in_channels].
    Output: per tail, its map in NjLayout(out_channels, in_phases / stride) (a scale's: the input's), as a value of
    n_out slots for its 2 n_out values: in the clear, x + i y with x the first n_out values and y the others (natural
    order), zero off the image positions (the ciphertext holds other values there, which the next fused op leaves
    out). One tail gives that value, several give them stacked on a new first axis.
    Levels: one per S1 level and one for the tails; the output is at target_output_scale.

    Args:
        in_channels, in_phases: The input map's NjLayout.
        tails: The tails, as above.
        s1_levels: S1's stage counts per level, first applied first, summing to log2(SLICE).
        input_order: "natural" or "s1" (NjLayout).
        target_output_scale: The output's scale.
    """

    OP_TYPE = HomOpType.FusedSlotsToCoefs

    def __init__(self, in_channels: int, in_phases: int, tails: list[dict], s1_levels, input_order: str,
                 target_output_scale: int) -> None:
        super().__init__()
        if input_order not in ("natural", "s1"):
            raise ValueError(f"input_order must be 'natural' or 's1'; got {input_order!r}")
        self.in_channels = in_channels
        self.in_phases = in_phases
        self.tails = tails
        self.s1_levels = tuple(s1_levels)
        self.input_order = input_order
        self.target_output_scale = target_output_scale

    def _output_layouts(self) -> list[NjLayout]:
        return [NjLayout(tail["out_channels"], self.in_phases // tail["stride"]) if tail["kind"] == "conv"
                else NjLayout(self.in_channels, self.in_phases) for tail in self.tails]

    def _tails_output(self, input: HomValue) -> HomValue:
        """The tails' coefficient-encoded outputs: one value of n_out slots, or several stacked."""
        n_out = {layout.size // 2 for layout in self._output_layouts()}
        if len(n_out) != 1:
            raise ValueError(f"the tails of one op must output maps of the same size; got {sorted(n_out)} slots")
        n_out = n_out.pop()
        if len(self.tails) == 1:
            return input.make_copy(tensor_shape=(n_out,), n_axis=0, n_slots=n_out)
        return input.make_copy(tensor_shape=(len(self.tails), n_out), n_axis=1, n_slots=n_out)

    def _data(self) -> tuple[torch.Tensor, ...]:
        data = self._require_clear_data()
        return (data,) if torch.is_tensor(data) else data

    def _apply_tails(self, x: torch.Tensor, data) -> torch.Tensor:
        """The tails on the map x [in_channels, H, W], data their tensors in order, as the op's clear output."""
        data = iter(data)
        outputs = []
        for tail, layout in zip(self.tails, self._output_layouts()):
            if tail["kind"] == "conv":
                weight, bias = next(data).to(x), next(data).to(x)
                y = functional.conv2d(x[None], weight, bias, stride=tail["stride"], padding=tail["kernel"] // 2)[0]
            else:
                y = x * next(data).to(x)[:, None, None]
            values = layout.pack(y)
            outputs.append(torch.complex(*values.reshape(2, -1)))
        return outputs[0] if len(outputs) == 1 else torch.stack(outputs)

    def infer_output_shape(self, input: HomValue, **kwargs) -> HomValue:
        size = NjLayout(self.in_channels, self.in_phases).size
        if input.tensor_shape != (2, size // 2):
            raise ValueError(f"HomFusedSlotsToCoefs takes the {size} values of its input map as (2, {size // 2}); got "
                             f"{input.tensor_shape}")
        return self._tails_output(input)

    def infer_output_level_and_scale(self, input: HomValue, hom_params=None, **kwargs) -> HomValue:
        output = infer_modswitch_by_num_levels(hom_params, input, num_levels=len(self.s1_levels) + 1, rows_budget=None)
        return output.make_copy(pt_scale=self.target_output_scale)

    def forward_clear(self, input):
        values = input.reshape(-1)
        if self.input_order == "s1":
            values = bit_reverse_slices(values)
        return self._apply_tails(NjLayout(self.in_channels, self.in_phases).unpack(values), self._data())
