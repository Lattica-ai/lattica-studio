"""See `operators/fhe/README.md` for usage details."""

import math

import torch
import torch.nn.functional as functional

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.ml.h_nj_conv import SUB, NjLayout, bit_reverse_slices, on_batch_axes
from lattica_build.params.level_and_scale_tracing import infer_modswitch_by_num_levels
from lattica_build.serialization.hom_op_pb2 import HomOpType


@on_batch_axes
class HomFusedSlotsToCoefs(HomOp):
    """A bootstrap's SlotsToCoefs (StC) with the next linear layers inside, on a map's values in slots: each linear
    layer, a tail, gets its own output, its map coefficient-encoded, as the next bootstrap takes it. A tail is
    {"kind": "conv", "stride"} (an odd kernel with zero padding kernel // 2, at most the map's phases p: a kernel tap
    then moves a sub-image by at most one row and one column, which NjLayout's zeros cover; the stride divides p) or
    {"kind": "scale"} (channel c times scale[c]). S1, the StC's first log2(S) stages for the slices of S values the
    tails read, acts inside each slice and runs once for all the tails.

    Input: the values of a map in NjLayout(C, p, dense), in the layout's slots_shape, in input_order "natural" or
    "s1"; the values off the image positions are ignored. data: per tail, in order, a conv's weight
    [out_channels, C, kernel, kernel] and bias [out_channels], or a scale's [C]. C comes from the first tail's tensor,
    and p from C and the number of values.
    Output: per tail, its map in the layout the tails read, at p / stride phases (a scale's: at p), coefficient-encoded
    as a value of n_out slots. A padded map has 2 n_out values: in the clear, x + i y with x the first n_out values
    and y the others (natural order), zero off the image positions (the ciphertext holds other values there, which
    the next fused op leaves out). A dense map has n_out values, the real parts; the ciphertext's imaginary parts
    hold what the convolution moved out of the slices, which a HomFusedBootstrap drops. One tail gives that value,
    several give them stacked on a new first axis. n_out is at most the input map's values and the ring's slots.
    Levels: one per S1 level and one for the tails; the output is at target_output_scale.

    Args:
        tails: The tails, as above.
        s1_levels: S1's stage counts per level, first applied first, summing to log2(S).
        input_order: "natural" or "s1" (NjLayout).
        target_output_scale: The output's scale.
        dense: The input map is in the dense NjLayout.
        padded_tails: The tails read a dense input, which must be in S1 order and fill the ring's slots, in the padded
            layout, which S1's first level moves it to. False: they read the map in the input's layout.
    """

    OP_TYPE = HomOpType.FusedSlotsToCoefs

    def __init__(self, tails: list[dict], s1_levels, input_order: str, target_output_scale: int, dense: bool = False,
                 padded_tails: bool = False) -> None:
        super().__init__()
        if input_order not in ("natural", "s1"):
            raise ValueError(f"input_order must be 'natural' or 's1'; got {input_order!r}")
        if padded_tails and not (dense and input_order == "s1"):
            raise ValueError("padded_tails takes a dense input in S1 order")
        self.tails = tails
        self.s1_levels = tuple(s1_levels)
        self.input_order = input_order
        self.target_output_scale = target_output_scale
        self.dense = dense
        self.padded_tails = padded_tails

    def _tail_tensors(self, data) -> list[tuple[dict, tuple[torch.Tensor, ...]]]:
        """Each tail with its tensors: (weight, bias) for a conv, (scale,) for a scale."""
        data = iter(data)
        return [(tail, (next(data), next(data)) if tail["kind"] == "conv" else (next(data),)) for tail in self.tails]

    def _input_layout(self, size: int, data) -> NjLayout:
        """The layout of the tails' input map of `size` values, data their tensors in order: its channels are those
        the first tail reads."""
        (tail, tensors), *_ = self._tail_tensors(data)
        return NjLayout.of_size(tensors[0].shape[1] if tail["kind"] == "conv" else tensors[0].shape[0], size,
                                self.dense)

    def _tail_layout(self, layout: NjLayout) -> NjLayout:
        """The layout the tails read the input map in: padded, or dense in the slices of their output maps, which a
        dense map at an odd phase count has in 64 values."""
        dense = self.dense and not self.padded_tails
        output = NjLayout(1, layout.phases // self.tails[0].get("stride", 1), dense)
        return NjLayout(layout.channels, layout.phases, dense, output.slice_size)

    def _tails_output(self, input: HomValue, layout: NjLayout, data, internal_n: int) -> HomValue:
        """The tails' coefficient-encoded outputs from a map in `layout`, data their tensors in order: one value of
        n_out slots, or several stacked. A conv outputs its weight's out_channels at phases / stride."""
        if self.padded_tails and layout.size != internal_n:
            raise ValueError(f"padded_tails takes a map that fills the ring's {internal_n} slots; this one has "
                             f"{layout.size} values")
        # the layout the tails read, and its phases along y, the fewest along an axis
        tail_layout = self._tail_layout(layout)
        if sum(self.s1_levels) != tail_layout.slice_size.bit_length() - 1:
            raise ValueError(f"s1_levels must sum to log2 of the {tail_layout.slice_size} values in a slice the tails "
                             f"read; got {self.s1_levels}")
        dense = tail_layout.dense
        phases = SUB * SUB * layout.phases // tail_layout.slice_size if dense else layout.phases
        for tail, tensors in self._tail_tensors(data):
            if tail["kind"] != "conv":
                continue
            kernel = tensors[0].shape[-1]
            if kernel % 2 == 0 or kernel // 2 > phases:
                raise ValueError(f"a conv tail's kernel must be odd, with kernel // 2 at most the map's phases "
                                 f"({phases}); got a kernel of {kernel}")
            if phases % tail["stride"]:
                raise ValueError(f"a conv tail's stride must divide the map's phases ({phases}); got "
                                 f"{tail['stride']}")
        n_out = {NjLayout(tensors[0].shape[0] if tail["kind"] == "conv" else layout.channels,
                          layout.phases // tail.get("stride", 1), dense).slots_shape[-1]
                 for tail, tensors in self._tail_tensors(data)}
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
        tail_layout = self._tail_layout(NjLayout(x.shape[0], x.shape[-1] // SUB, self.dense))
        dense = tail_layout.dense
        # a read past a row's end lands py image rows down
        py = SUB * x.shape[-1] // tail_layout.slice_size
        for tail, tensors in self._tail_tensors(data):
            if tail["kind"] == "conv":
                weight, bias = (tensor.to(x) for tensor in tensors)
                pad = weight.shape[-1] // 2
                padded = functional.pad(x, (pad, pad, pad, pad))
                if dense and pad == 1:
                    # the pad right of row r holds pixel (r + py, 0), the pad left of it pixel (r - py, W - 1)
                    padded[:, :-py - 1, -1] = x[:, py - 1:, 0]
                    padded[:, py + 1:, 0] = x[:, :1 - py or None, -1]
                y = functional.conv2d(padded[None], weight, bias, stride=tail["stride"])[0]
            else:
                y = x * tensors[0].to(x)[:, None, None]
            values = NjLayout(y.shape[0], y.shape[-1] // SUB, dense).pack(y)
            outputs.append(torch.complex(values, torch.zeros_like(values)) if dense
                           else torch.complex(*values.reshape(2, -1)))
        return outputs[0] if len(outputs) == 1 else torch.stack(outputs)

    def own_axes(self):
        # a padded map comes as its two parts
        return 1 if self.dense else 2

    def infer_output_shape(self, input: HomValue, internal_n=None, **kwargs) -> HomValue:
        data = self._data()
        layout = self._input_layout(math.prod(input.tensor_shape), data)
        if input.tensor_shape != layout.slots_shape:
            raise ValueError(f"HomFusedSlotsToCoefs takes the values of its input map as {layout.slots_shape}; got "
                             f"{input.tensor_shape}")
        return self._tails_output(input, layout, data, internal_n)

    def infer_output_level_and_scale(self, input: HomValue, hom_params=None, **kwargs) -> HomValue:
        output = infer_modswitch_by_num_levels(hom_params, input, num_levels=len(self.s1_levels) + 1, rows_budget=None)
        return output.make_copy(pt_scale=self.target_output_scale)

    def forward_clear(self, input):
        values = input.reshape(-1)
        data = self._data()
        layout = self._input_layout(values.shape[-1], data)
        if self.input_order == "s1":
            values = bit_reverse_slices(values, layout.slice_size)
        return self._apply_tails(layout.unpack(values), data)
