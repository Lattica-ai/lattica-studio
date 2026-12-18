"""See `operators/fhe/README.md` for usage details."""

import math

import torch
import torch.nn.functional as functional

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.ml.h_nj_conv import SLICE, NjLayout, bit_reverse_slices, check_fills_slot_period
from lattica_build.params.level_and_scale_tracing import infer_modswitch_by_num_levels
from lattica_build.serialization.hom_op_pb2 import HomOpType


class HomFusedSlotsToCoefs(HomOp):
    """A bootstrap's SlotsToCoefs (StC) with the next linear layers inside, on a map's values in slots: each linear
    layer, a tail, gets its own output, its map coefficient-encoded, as the next bootstrap takes it. A tail is
    {"kind": "conv", "stride"} (a square odd kernel with zero padding kernel // 2, which reads a sub-image
    ceil((kernel // 2) / p) rows and columns beyond its edges at the map's phases p, at most the layout's pad, whose
    zeros cover them; the stride divides p) or
    {"kind": "scale"} (channel c times scale[c]). S1, the StC's first log2(SLICE) stages, acts inside each slice and
    runs once for all the tails.

    Input: the 2 n_slots values of a map in NjLayout at p = `phases` phases, in input_order "natural" or "s1":
    (2, n_slots) in two ciphertexts when the ring has n_slots slots, else (2 n_slots,) in one; the values off the
    image positions are ignored. The map has the channels that the values hold, at least two slices. data: per tail,
    in order, a conv's weight [out_channels, in_channels, kernel, kernel] and bias [out_channels], or a scale's
    [channels]; a tail reads the map's first channels.
    Output: per tail, its map in NjLayout at p / stride phases (a scale's: at p), as a value of n_out slots for its
    2 n_out values: in the clear, x + i y with x the first n_out values and y the others (natural order), zero off the
    image positions (the ciphertext holds other values there, which the next fused op leaves out). n_out is the
    smallest power of two, at least SLICE, whose map holds every tail's channels; a map's first channels are its
    tail's and the others are zero. One tail gives that value, several give them stacked on a new first axis. n_out is
    at most the input map's 2 n_slots and the ring's slots.
    Levels: one per S1 level and one for the tails; the output is at target_output_scale.

    Args:
        tails: The tails, as above.
        s1_levels: S1's stage counts per level, first applied first, summing to log2(SLICE).
        input_order: "natural" or "s1" (NjLayout).
        target_output_scale: The output's scale.
        phases: The input map's phases.
        pad: The layouts' pad (NjLayout).
    """

    OP_TYPE = HomOpType.FusedSlotsToCoefs

    def __init__(self, tails: list[dict], s1_levels, input_order: str, target_output_scale: int, phases: int,
                 pad: int = 1) -> None:
        super().__init__()
        if input_order not in ("natural", "s1"):
            raise ValueError(f"input_order must be 'natural' or 's1'; got {input_order!r}")
        stages = SLICE.bit_length() - 1
        if any(not isinstance(level, int) or level < 1 for level in s1_levels) or sum(s1_levels) != stages:
            raise ValueError(f"s1_levels must be positive ints that sum to S1's {stages} stages; got {s1_levels!r}")
        for tail in tails:
            if tail.get("kind") not in ("conv", "scale"):
                raise ValueError(f"a tail's kind must be 'conv' or 'scale'; got {tail.get('kind')!r}")
            stride = tail.get("stride")
            if tail["kind"] == "conv" and (not isinstance(stride, int) or stride < 1):
                raise ValueError(f"a conv tail takes a positive int stride; got {stride!r}")
        self.tails = tails
        self.s1_levels = tuple(s1_levels)
        self.input_order = input_order
        self.target_output_scale = target_output_scale
        self.phases = phases
        self.pad = pad

    def _tail_tensors(self, data) -> list[tuple[dict, tuple[torch.Tensor, ...]]]:
        """Each tail with its tensors: (weight, bias) for a conv, (scale,) for a scale."""
        expected = sum(2 if tail["kind"] == "conv" else 1 for tail in self.tails)
        if len(data) != expected:
            raise ValueError(f"the tails take {expected} tensors, a conv's weight and bias and a scale's scale; got "
                             f"{len(data)}")
        data = iter(data)
        return [(tail, (next(data), next(data)) if tail["kind"] == "conv" else (next(data),)) for tail in self.tails]

    def _output_layouts(self, layout: NjLayout, data) -> list[NjLayout]:
        """Each tail's output layout, for the input map's `layout` and the tails' tensors in order: at phases / stride
        (a scale's: at the input's), all of the size that holds every tail's channels."""
        return NjLayout.fitting([(tensors[0].shape[0], layout.phases // tail.get("stride", 1))
                                 for tail, tensors in self._tail_tensors(data)], layout.pad)

    def _tails_output(self, input: HomValue, layout: NjLayout, data, internal_n: int) -> HomValue:
        """The tails' coefficient-encoded outputs from a map in `layout`, data their tensors in order: one value of
        n_out slots, or several stacked."""
        for tail, tensors in self._tail_tensors(data):
            channels = tensors[0].shape[1] if tail["kind"] == "conv" else tensors[0].shape[0]
            if channels > layout.channels:
                raise ValueError(f"a tail reads {channels} channels of a map that holds {layout.channels} at "
                                 f"{layout.phases} phases")
            if tail["kind"] != "conv":
                continue
            height, kernel = tensors[0].shape[-2:]
            if height != kernel or kernel % 2 == 0 or math.ceil((kernel // 2) / layout.phases) > layout.pad:
                raise ValueError(f"a conv tail's kernel must be square and odd, and read at most the layout's pad "
                                 f"({layout.pad}) rows and columns beyond a sub-image at the map's phases "
                                 f"({layout.phases}); got a kernel of {height} x {kernel}")
            if layout.phases % tail["stride"]:
                raise ValueError(f"a conv tail's stride must divide the map's phases ({layout.phases}); got "
                                 f"{tail['stride']}")
        n_out = self._output_layouts(layout, data)[0].size // 2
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
        """The tails on the map x [C, H, W] in `layout`, data their tensors in order, as the op's clear output."""
        outputs = []
        for (tail, tensors), output in zip(self._tail_tensors(data), self._output_layouts(layout, data)):
            if tail["kind"] == "conv":
                weight, bias = (tensor.to(x) for tensor in tensors)
                y = functional.conv2d(x[None, :weight.shape[1]], weight, bias, stride=tail["stride"],
                                      padding=weight.shape[-1] // 2)[0]
            else:
                scale = tensors[0].to(x)
                y = x[:len(scale)] * scale[:, None, None]
            outputs.append(torch.complex(*output.pack(y).reshape(2, -1)))
        return outputs[0] if len(outputs) == 1 else torch.stack(outputs)

    def infer_output_is_complex(self, input: HomValue) -> bool:
        return True

    def infer_output_shape(self, input: HomValue, internal_n: int, **kwargs) -> HomValue:
        if input.is_complex:
            raise ValueError("HomFusedSlotsToCoefs takes a map's real values in slots, not a coefficient-encoded map")
        check_fills_slot_period("HomFusedSlotsToCoefs", input)
        size = math.prod(input.tensor_shape)
        if input.tensor_shape != ((2, internal_n) if size == 2 * internal_n else (size,)):
            raise ValueError(f"HomFusedSlotsToCoefs takes the values of its input map as (2, n_slots) when the ring "
                             f"has n_slots slots, else as (2 n_slots,); got {input.tensor_shape} on a ring of "
                             f"{internal_n} slots")
        if size < 2 * SLICE:
            raise ValueError(f"HomFusedSlotsToCoefs takes a map of at least two slices, {2 * SLICE} values; got {size}")
        layout = NjLayout.of_size(size, self.phases, self.pad)
        return self._tails_output(input, layout, self._data(), internal_n)

    def infer_output_level_and_scale(self, input: HomValue, hom_params=None, **kwargs) -> HomValue:
        output = infer_modswitch_by_num_levels(hom_params, input, num_levels=len(self.s1_levels) + 1, rows_budget=None)
        return output.make_copy(pt_scale=self.target_output_scale)

    def forward_clear(self, input):
        values = input.reshape(-1)
        if self.input_order == "s1":
            values = bit_reverse_slices(values)
        layout = NjLayout.of_size(values.shape[-1], self.phases, self.pad)
        return self._apply_tails(layout.unpack(values), layout, self._data())
