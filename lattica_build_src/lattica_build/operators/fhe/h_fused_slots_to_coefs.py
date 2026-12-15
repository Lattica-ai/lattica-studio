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
    {"kind": "conv", "stride"} (a square odd kernel with zero padding kernel // 2; on a padded map at p phases it
    reads a sub-image ceil((kernel // 2) / p) rows and columns beyond its edges, at most the layout's pad, whose zeros
    cover them, and on a dense map its reads past a row's ends land on other rows, as NjLayout states; the stride
    divides the phases, a dense map's along y) or
    {"kind": "scale"} (channel c times scale[c]). S1, the StC's first log2(S) stages for the slices of S values the
    tails read, acts inside each slice and runs once for all the tails.

    Input: the values of a map in NjLayout at p = `phases` phases, padded or dense, in input_order "natural" or "s1":
    a dense map's n_slots values in one ciphertext, (n_slots,); a padded map's 2 n_slots values in two ciphertexts
    when the ring has n_slots slots, (2, n_slots), else in one, (2 n_slots,). The values off the image positions are
    ignored. The map has the channels that the values hold. data: per tail, in order, a conv's weight
    [out_channels, in_channels, kernel, kernel] and bias [out_channels], or a scale's [channels]; a tail reads the
    map's first channels.
    Output: per tail, its map in the layout the tails read, at p / stride phases (a scale's: at p), coefficient-encoded
    as a value of n_out slots. A padded map has 2 n_out values: in the clear, x + i y with x the first n_out values
    and y the others (natural order), zero off the image positions (the ciphertext holds other values there, which
    the next fused op leaves out). A dense map has n_out values, the real parts; the ciphertext's imaginary parts
    hold what the convolution moved out of the slices, which a HomFusedBootstrap drops. n_out is the smallest power
    of two whose map holds every tail's channels; a map's first channels are its tail's and the others are zero. One
    tail gives that value, several give them stacked on a new first axis. n_out is at most the input map's values and
    the ring's slots.
    Levels: one per S1 level and one for the tails; the output is at target_output_scale.

    Args:
        tails: The tails, as above.
        s1_levels: S1's stage counts per level, first applied first, summing to log2(S).
        input_order: "natural" or "s1" (NjLayout).
        target_output_scale: The output's scale.
        phases: The input map's phases.
        pad: The layouts' pad (NjLayout).
        dense: The input map is in the dense NjLayout.
        padded_tails: The tails read a dense input, which must be in S1 order and fill the ring's slots, in the padded
            layout, which S1's first level moves it to. False: they read the map in the input's layout.
    """

    OP_TYPE = HomOpType.FusedSlotsToCoefs

    def __init__(self, tails: list[dict], s1_levels, input_order: str, target_output_scale: int, phases: int,
                 pad: int = 1, dense: bool = False, padded_tails: bool = False) -> None:
        super().__init__()
        if input_order not in ("natural", "s1"):
            raise ValueError(f"input_order must be 'natural' or 's1'; got {input_order!r}")
        if padded_tails and not (dense and input_order == "s1"):
            raise ValueError("padded_tails takes a dense input in S1 order")
        self.tails = tails
        self.s1_levels = tuple(s1_levels)
        self.input_order = input_order
        self.target_output_scale = target_output_scale
        self.phases = phases
        self.pad = pad
        self.dense = dense
        self.padded_tails = padded_tails

    def _tail_tensors(self, data) -> list[tuple[dict, tuple[torch.Tensor, ...]]]:
        """Each tail with its tensors: (weight, bias) for a conv, (scale,) for a scale."""
        data = iter(data)
        return [(tail, (next(data), next(data)) if tail["kind"] == "conv" else (next(data),)) for tail in self.tails]

    def _tails_layout(self, layout: NjLayout) -> NjLayout:
        """The layout in which the tails read the input map of `layout`: the padded one of the same channels with
        padded_tails, else the input's, a dense one in the slices of the tails' output maps (64 values when those are
        at an odd phase count)."""
        if self.padded_tails:
            return NjLayout(layout.channels, layout.phases, layout.pad)
        if not layout.dense:
            return layout
        output = NjLayout(1, layout.phases // self.tails[0].get("stride", 1), dense=True)
        return NjLayout(layout.channels, layout.phases, layout.pad, True, output.slice_size)

    def _output_layouts(self, layout: NjLayout, data) -> list[NjLayout]:
        """Each tail's output layout, for the `layout` the tails read and the tails' tensors in order: at
        phases / stride (a scale's: at the input's), all of the size that holds every tail's channels."""
        return NjLayout.fitting([(tensors[0].shape[0], layout.phases // tail.get("stride", 1))
                                 for tail, tensors in self._tail_tensors(data)], layout.pad, layout.dense)

    def _tails_output(self, input: HomValue, layout: NjLayout, data, internal_n: int) -> HomValue:
        """The tails' coefficient-encoded outputs from a map in `layout`, data their tensors in order: one value of
        n_out slots, or several stacked."""
        if self.padded_tails and layout.size != internal_n:
            raise ValueError(f"padded_tails takes a map that fills the ring's {internal_n} slots; this one has "
                             f"{layout.size} values")
        read = self._tails_layout(layout)
        if sum(self.s1_levels) != read.slice_size.bit_length() - 1:
            raise ValueError(f"s1_levels must sum to log2 of the {read.slice_size} values in a slice the tails read; "
                             f"got {self.s1_levels}")
        # the phases along y, the fewest along an axis
        phases = SUB * SUB * read.phases // read.slice_size if read.dense else read.phases
        for tail, tensors in self._tail_tensors(data):
            channels = tensors[0].shape[1] if tail["kind"] == "conv" else tensors[0].shape[0]
            if channels > read.channels:
                raise ValueError(f"a tail reads {channels} channels of a map that holds {read.channels} at "
                                 f"{read.phases} phases")
            if tail["kind"] != "conv":
                continue
            height, kernel = tensors[0].shape[-2:]
            if height != kernel or kernel % 2 == 0 or (
                    not read.dense and math.ceil((kernel // 2) / phases) > read.pad):
                raise ValueError(f"a conv tail's kernel must be square and odd, and on a padded map read at most the "
                                 f"layout's pad ({read.pad}) rows and columns beyond a sub-image at the map's phases "
                                 f"({phases}); got a kernel of {height} x {kernel}")
            if phases % tail["stride"]:
                raise ValueError(f"a conv tail's stride must divide the map's phases ({phases}); got "
                                 f"{tail['stride']}")
        n_out = self._output_layouts(read, data)[0].slots_shape[-1]
        if n_out > min(layout.size, internal_n):
            raise ValueError(f"the tails' output of {n_out} slots must fit the input map's {layout.size} values and "
                             f"the ring's {internal_n} slots")
        if len(self.tails) == 1:
            return input.make_copy(tensor_shape=(n_out,), n_axis=0, n_slots=n_out)
        return input.make_copy(tensor_shape=(len(self.tails), n_out), n_axis=1, n_slots=n_out)

    def _data(self) -> tuple[torch.Tensor, ...]:
        data = self._require_clear_data()
        return (data,) if torch.is_tensor(data) else data

    def _apply_tails(self, x: torch.Tensor, layout: NjLayout, data) -> torch.Tensor:
        """The tails on the map x [C, H, W] of the input's `layout`, data their tensors in order, as the op's clear
        output."""
        outputs = []
        read = self._tails_layout(layout)
        # a dense map's read past a row's end lands py image rows down
        py = SUB * SUB * read.phases // read.slice_size
        for (tail, tensors), output in zip(self._tail_tensors(data), self._output_layouts(read, data)):
            if tail["kind"] == "conv":
                weight, bias = (tensor.to(x) for tensor in tensors)
                pad = weight.shape[-1] // 2
                padded = functional.pad(x[:weight.shape[1]], (pad, pad, pad, pad))
                if read.dense:
                    # The pad right of row r holds the first pixels of row r + py, and the pad left of it the last
                    # pixels of row r - py; a row off the image is zero. Row r of the image is row r + pad + py of
                    # tall.
                    tall = functional.pad(x[:weight.shape[1]], (0, 0, pad + py, pad + py))
                    padded[:, :, -pad:] = tall[:, 2 * py:, :pad]
                    padded[:, :, :pad] = tall[:, :-2 * py, -pad:]
                y = functional.conv2d(padded[None], weight, bias, stride=tail["stride"])[0]
            else:
                scale = tensors[0].to(x)
                y = x[:len(scale)] * scale[:, None, None]
            values = output.pack(y)
            outputs.append(torch.complex(values, torch.zeros_like(values)) if read.dense
                           else torch.complex(*values.reshape(2, -1)))
        return outputs[0] if len(outputs) == 1 else torch.stack(outputs)

    def own_axes(self):
        # a padded map comes as its two parts
        return 1 if self.dense else 2

    def infer_output_shape(self, input: HomValue, internal_n: int, **kwargs) -> HomValue:
        size = math.prod(input.tensor_shape)
        two_parts = not self.dense and size == 2 * internal_n
        if input.tensor_shape != ((2, internal_n) if two_parts else (size,)):
            raise ValueError(f"HomFusedSlotsToCoefs takes the values of a padded map as (2, n_slots) when the ring "
                             f"has n_slots slots, and of any other map as one value; got {input.tensor_shape} on a "
                             f"ring of {internal_n} slots")
        layout = NjLayout.of_size(size, self.phases, self.pad, self.dense)
        return self._tails_output(input, layout, self._data(), internal_n)

    def infer_output_is_complex(self, input: HomValue) -> bool:
        # a coefficient-encoded map uses the imaginary parts: they hold a padded map's y, or for a dense map what the
        # convolution moved out of its slices
        return True

    def infer_output_level_and_scale(self, input: HomValue, hom_params=None, **kwargs) -> HomValue:
        output = infer_modswitch_by_num_levels(hom_params, input, num_levels=len(self.s1_levels) + 1, rows_budget=None)
        return output.make_copy(pt_scale=self.target_output_scale)

    def forward_clear(self, input):
        values = input.reshape(-1)
        layout = NjLayout.of_size(values.shape[-1], self.phases, self.pad, self.dense)
        if self.input_order == "s1":
            values = bit_reverse_slices(values, layout.slice_size)
        return self._apply_tails(layout.unpack(values), layout, self._data())
