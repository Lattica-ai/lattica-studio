"""See `operators/fhe/README.md` for usage details."""

import torch
import torch.nn.functional as functional

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.ml.h_nj_conv import NjLayout, bit_reverse_slices, on_batch_axes
from lattica_build.params.level_and_scale_tracing import infer_modswitch_by_num_levels
from lattica_build.serialization.hom_op_pb2 import HomOpType


@on_batch_axes
class HomFusedSlotsToCoefs(HomOp):
    """A bootstrap's SlotsToCoefs (StC) with the next linear layers inside, on a map's values in slots: each linear
    layer, a tail, gets its own output, its map coefficient-encoded, as the next bootstrap takes it. A tail is
    {"kind": "conv", "out_channels", "kernel", "stride"} (zero padding kernel // 2) or {"kind": "scale"} (channel c
    times scale[c]). S1, the StC's first log2(SLICE) stages, acts inside each slice and runs once for all the tails.

    Input: the values of a map in NjLayout(in_channels, in_phases, dense), in the layout's slots_shape, in
    input_order "natural" or "s1"; the values off the image positions are ignored. data: per tail, in order, a conv's
    weight [out_channels, in_channels, kernel, kernel] and bias [out_channels], or a scale's [in_channels].
    Output: per tail, its map in the layout the tails read, at in_phases / stride phases (a scale's: at in_phases),
    coefficient-encoded as a value of n_out slots. A padded map has 2 n_out values: in the clear, x + i y with x the
    first n_out values and y the others (natural order), zero off the image positions (the ciphertext holds other
    values there, which the next fused op leaves out). A dense map has n_out values, the real parts; the ciphertext's
    imaginary parts hold what the convolution moved out of the slices, which a HomFusedBootstrap drops. One tail
    gives that value, several give them stacked on a new first axis.
    Levels: one per S1 level and one for the tails; the output is at target_output_scale.

    Args:
        in_channels, in_phases, dense: The input map's NjLayout.
        tails: The tails, as above.
        s1_levels: S1's stage counts per level, first applied first, summing to log2(SLICE).
        input_order: "natural" or "s1" (NjLayout).
        target_output_scale: The output's scale.
        padded_tails: The tails read a dense input, which must fill the ring's slots, in the padded layout, which S1's
            first level moves it to. False: they read the map in the input's layout.
    """

    OP_TYPE = HomOpType.FusedSlotsToCoefs

    def __init__(self, in_channels: int, in_phases: int, tails: list[dict], s1_levels, input_order: str,
                 target_output_scale: int, dense: bool = False, padded_tails: bool = False) -> None:
        super().__init__()
        if input_order not in ("natural", "s1"):
            raise ValueError(f"input_order must be 'natural' or 's1'; got {input_order!r}")
        if padded_tails and not dense:
            raise ValueError("padded_tails takes a dense input")
        self.in_channels = in_channels
        self.in_phases = in_phases
        self.dense = dense
        self.padded_tails = padded_tails
        self.tails = tails
        self.s1_levels = tuple(s1_levels)
        self.input_order = input_order
        self.target_output_scale = target_output_scale

    def _output_layouts(self) -> list[NjLayout]:
        dense = self.dense and not self.padded_tails
        return [NjLayout(tail["out_channels"], self.in_phases // tail["stride"], dense) if tail["kind"] == "conv"
                else NjLayout(self.in_channels, self.in_phases, dense) for tail in self.tails]

    def _tails_output(self, input: HomValue) -> HomValue:
        """The tails' coefficient-encoded outputs: one value of n_out slots, or several stacked."""
        n_out = {layout.slots_shape[-1] for layout in self._output_layouts()}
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
        dense, py = self.dense and not self.padded_tails, self.in_phases // 2
        for tail, layout in zip(self.tails, self._output_layouts()):
            if tail["kind"] == "conv":
                weight, bias = next(data).to(x), next(data).to(x)
                pad = tail["kernel"] // 2
                padded = functional.pad(x, (pad, pad, pad, pad))
                if dense and pad == 1:
                    # the pad right of row r holds pixel (r + py, 0), the pad left of it pixel (r - py, W - 1)
                    padded[:, :-py - 1, -1] = x[:, py - 1:, 0]
                    padded[:, py + 1:, 0] = x[:, :1 - py or None, -1]
                y = functional.conv2d(padded[None], weight, bias, stride=tail["stride"])[0]
            else:
                y = x * next(data).to(x)[:, None, None]
            values = layout.pack(y)
            outputs.append(torch.complex(values, torch.zeros_like(values)) if dense
                           else torch.complex(*values.reshape(2, -1)))
        return outputs[0] if len(outputs) == 1 else torch.stack(outputs)

    def own_axes(self):
        # a map that fills the ring twice comes as its two parts
        return len(NjLayout(self.in_channels, self.in_phases, self.dense).slots_shape)

    def infer_output_shape(self, input: HomValue, **kwargs) -> HomValue:
        shape = NjLayout(self.in_channels, self.in_phases, self.dense).slots_shape
        if input.tensor_shape != shape:
            raise ValueError(f"HomFusedSlotsToCoefs takes the values of its input map as {shape}; got "
                             f"{input.tensor_shape}")
        return self._tails_output(input)

    def infer_output_level_and_scale(self, input: HomValue, hom_params=None, **kwargs) -> HomValue:
        output = infer_modswitch_by_num_levels(hom_params, input, num_levels=len(self.s1_levels) + 1, rows_budget=None)
        return output.make_copy(pt_scale=self.target_output_scale)

    def forward_clear(self, input):
        values = input.reshape(-1)
        if self.input_order == "s1":
            values = bit_reverse_slices(values)
        return self._apply_tails(NjLayout(self.in_channels, self.in_phases, self.dense).unpack(values), self._data())
