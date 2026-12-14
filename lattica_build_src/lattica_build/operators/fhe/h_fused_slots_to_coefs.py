"""See `operators/fhe/README.md` for usage details."""

import math

import torch
import torch.nn.functional as functional

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.ml.h_nj_conv import SUB, NjLayout, bit_reverse_slices
from lattica_build.params.level_and_scale_tracing import infer_modswitch_by_num_levels
from lattica_build.serialization.hom_op_pb2 import HomOpType


class HomFusedSlotsToCoefs(HomOp):
    """A bootstrap's SlotsToCoefs (StC) with the next linear layers inside, on a map's values in slots: each linear
    layer, a tail, gets its own output, its map coefficient-encoded, as the next bootstrap takes it. A tail is
    {"kind": "conv", "stride"} (an odd kernel with zero padding kernel // 2, which reads a sub-image
    ceil((kernel // 2) / p) rows and columns beyond its edges at the map's phases p, at most the layout's pad, whose
    zeros cover them; the stride divides p) or
    {"kind": "scale"} (channel c times scale[c]). S1, the StC's first log2(SLICE) stages, acts inside each slice and
    runs once for all the tails.

    Input: the 2 n_slots values of a map in NjLayout(C, p, pad), as (2, n_slots), in input_order "natural" or "s1"; the
    values off the image positions are ignored. data: per tail, in order, a conv's weight
    [out_channels, C, kernel, kernel] and bias [out_channels], or a scale's [C]. C comes from the first tail's tensor,
    and p from C and the 2 n_slots values.
    Output: per tail, its map in NjLayout(out_channels, p / stride, pad) (a scale's: the input's), as a value of
    n_out slots for its 2 n_out values: in the clear, x + i y with x the first n_out values and y the others (natural
    order), zero off the image positions (the ciphertext holds other values there, which the next fused op leaves
    out). One tail gives that value, several give them stacked on a new first axis. n_out is at most the input map's
    2 n_slots and the ring's slots.
    Levels: one per S1 level and one for the tails; the output is at target_output_scale.

    Args:
        tails: The tails, as above.
        s1_levels: S1's stage counts per level, first applied first, summing to log2(SLICE).
        input_order: "natural" or "s1" (NjLayout).
        target_output_scale: The output's scale.
        pad: The layouts' pad (NjLayout).
    """

    OP_TYPE = HomOpType.FusedSlotsToCoefs

    def __init__(self, tails: list[dict], s1_levels, input_order: str, target_output_scale: int,
                 pad: int = 1) -> None:
        super().__init__()
        if input_order not in ("natural", "s1"):
            raise ValueError(f"input_order must be 'natural' or 's1'; got {input_order!r}")
        self.tails = tails
        self.s1_levels = tuple(s1_levels)
        self.input_order = input_order
        self.target_output_scale = target_output_scale
        self.pad = pad

    def _tail_tensors(self, data) -> list[tuple[dict, tuple[torch.Tensor, ...]]]:
        """Each tail with its tensors: (weight, bias) for a conv, (scale,) for a scale."""
        data = iter(data)
        return [(tail, (next(data), next(data)) if tail["kind"] == "conv" else (next(data),)) for tail in self.tails]

    def _input_layout(self, size: int, data) -> NjLayout:
        """The layout of the tails' input map of `size` values, data their tensors in order: its channels are those
        the first tail reads."""
        (tail, tensors), *_ = self._tail_tensors(data)
        return NjLayout.of_size(tensors[0].shape[1] if tail["kind"] == "conv" else tensors[0].shape[0], size,
                                self.pad)

    def _tails_output(self, input: HomValue, layout: NjLayout, data, internal_n: int) -> HomValue:
        """The tails' coefficient-encoded outputs from a map in `layout`, data their tensors in order: one value of
        n_out slots, or several stacked. A conv outputs its weight's out_channels at phases / stride."""
        for tail, tensors in self._tail_tensors(data):
            if tail["kind"] != "conv":
                continue
            kernel = tensors[0].shape[-1]
            if kernel % 2 == 0 or math.ceil((kernel // 2) / layout.phases) > layout.pad:
                raise ValueError(f"a conv tail's kernel must be odd, and read at most the layout's pad "
                                 f"({layout.pad}) rows and columns beyond a sub-image at the map's phases "
                                 f"({layout.phases}); got a kernel of {kernel}")
            if layout.phases % tail["stride"]:
                raise ValueError(f"a conv tail's stride must divide the map's phases ({layout.phases}); got "
                                 f"{tail['stride']}")
        n_out = {NjLayout(tensors[0].shape[0], layout.phases // tail["stride"], layout.pad).size // 2
                 if tail["kind"] == "conv" else layout.size // 2 for tail, tensors in self._tail_tensors(data)}
        if len(n_out) != 1:
            raise ValueError(f"the tails of one op must output maps of the same size; got {sorted(n_out)} slots")
        n_out = n_out.pop()
        if n_out > min(layout.size, internal_n):
            raise ValueError(f"the tails' output of {n_out} slots must fit the input map's {layout.size} values and "
                             f"the ring's {internal_n} slots")
        if len(self.tails) == 1:
            return input.make_copy(tensor_shape=(n_out,), n_axis=0, n_slots=n_out)
        return input.make_copy(tensor_shape=(len(self.tails), n_out), n_axis=1, n_slots=n_out)

    def _data(self) -> tuple[torch.Tensor, ...]:
        data = self._require_clear_data()
        return (data,) if torch.is_tensor(data) else data

    def _apply_tails(self, x: torch.Tensor, data) -> torch.Tensor:
        """The tails on the map x [C, H, W], data their tensors in order, as the op's clear output."""
        outputs = []
        for tail, tensors in self._tail_tensors(data):
            if tail["kind"] == "conv":
                weight, bias = (tensor.to(x) for tensor in tensors)
                y = functional.conv2d(x[None], weight, bias, stride=tail["stride"], padding=weight.shape[-1] // 2)[0]
            else:
                y = x * tensors[0].to(x)[:, None, None]
            values = NjLayout(y.shape[0], y.shape[-1] // SUB, self.pad).pack(y)
            outputs.append(torch.complex(*values.reshape(2, -1)))
        return outputs[0] if len(outputs) == 1 else torch.stack(outputs)

    def infer_output_shape(self, input: HomValue, internal_n=None, **kwargs) -> HomValue:
        n_slots = input.tensor_shape[-1]
        if input.tensor_shape != (2, n_slots):
            raise ValueError(f"HomFusedSlotsToCoefs takes the values of its input map as (2, n_slots); got "
                             f"{input.tensor_shape}")
        data = self._data()
        return self._tails_output(input, self._input_layout(2 * n_slots, data), data, internal_n)

    def infer_output_level_and_scale(self, input: HomValue, hom_params=None, **kwargs) -> HomValue:
        output = infer_modswitch_by_num_levels(hom_params, input, num_levels=len(self.s1_levels) + 1, rows_budget=None)
        return output.make_copy(pt_scale=self.target_output_scale)

    def forward_clear(self, input):
        values = input.reshape(-1)
        if self.input_order == "s1":
            values = bit_reverse_slices(values)
        data = self._data()
        return self._apply_tails(self._input_layout(values.shape[-1], data).unpack(values), data)
