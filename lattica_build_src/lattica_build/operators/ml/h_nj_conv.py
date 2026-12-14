"""See `operators/ml/README.md` for usage details."""

import functools
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.params.level_and_scale_tracing import infer_optional_modswitch
from lattica_build.serialization.hom_op_pb2 import HomOpType

SLICE = 128        # values per slice, except in a dense map's 64-value slices (NjLayout.slice_size)
SUB = 8            # pixels in a row of a slice's sub-image
ROW = SUB + 1      # the coefficient distance between two rows of the sub-image in the padded layout


@functools.cache
def bitrev(size: int) -> torch.Tensor:
    """bitrev(size)[k]: k with its log2(size) bits reversed."""
    return torch.tensor([int(f"{k:0{size.bit_length() - 1}b}"[::-1], 2) for k in range(size)])


def bit_reverse_slices(values: torch.Tensor, size: int = SLICE) -> torch.Tensor:
    """Values [..., n] with the positions inside every slice of `size` values bit-reversed: natural order to S1 order
    and back (the permutation is its own inverse)."""
    return values.reshape(*values.shape[:-1], -1, size)[..., bitrev(size)].reshape(values.shape)


@dataclass(frozen=True)
class NjLayout:
    """A (C, 8 p, 8 p) map as slices of slice_size values, p = phases, padded or dense.

    Padded: C p**2 slices. Slice (c p + a) p + b holds the sub-image X[c, p i + a, p j + b] (i, j < 8) at coefficient
    i * ROW + j, and zeros at the other coefficients: a zero after each row of 8, then a zero tail. A 3 x 3
    convolution reads a sub-image one row or column beyond its edges, which lands on these zeros: the convolution's
    zero padding. The map's values fill a ciphertext's slots twice, as x + i y.

    Dense (p even): C p**2 / 2 slices, with p / 2 phases along y. Slice (c p / 2 + a) p + b holds the sub-image
    X[c, (p / 2) i + a, p j + b] (i < 16, j < 8) at coefficient 8 i + j: every coefficient is a pixel, and the map's
    values fill the real parts of a ciphertext's slots. A 3 x 3 convolution's read past a row's end lands on the
    first pixel p / 2 rows down, and a read before a row's start on the last pixel p / 2 rows up; a read above or
    below the image is zero.

    Dense at an odd p: slices of 64 values, p phases along each axis, C p**2 slices. Slice (c p + a) p + b holds the
    8 x 8 sub-image X[c, p i + a, p j + b] at coefficient 8 i + j; a convolution reads past a row's end the first
    pixel p rows down. slice_size can also be set to 64 for a dense map at an even p, which then has this form too.

    The values are in natural order: coefficient k of slice s at position s * slice_size + k. A bootstrap holds them
    in S1 order, bit_reverse_slices of the natural order."""

    channels: int
    phases: int
    dense: bool = False
    slice_size: int | None = None   # None: 64 for a dense map at an odd phase count, else SLICE

    def __post_init__(self):
        if self.slice_size is None:
            object.__setattr__(self, "slice_size", SUB * SUB if self.dense and self.phases % 2 else SLICE)

    @classmethod
    def of_size(cls, channels: int, size: int, dense: bool = False) -> "NjLayout":
        """The layout, padded or dense, of a map of `channels` channels in `size` values."""
        layout = cls(channels, math.isqrt(size // (channels * (SUB * SUB if dense else SLICE))), dense)
        if layout.size != size:
            raise ValueError(f"{size} values do not hold {channels} channels at a whole number of phases")
        return layout

    @property
    def size(self) -> int:
        return self.channels * self.phases ** 2 * (SUB * SUB if self.dense else SLICE)

    @property
    def slots_shape(self) -> tuple[int, ...]:
        """The shape of the map's values as ciphertexts hold them: x and y for a padded map, one for a dense one."""
        return (self.size,) if self.dense else (2, self.size // 2)

    def slot(self, channel, row, column):
        """The position of each (channel, row, column); takes ints or index arrays, numpy or torch."""
        p = self.phases
        py, row_step = (SUB * SUB * p // self.slice_size, SUB) if self.dense else (p, ROW)
        return ((channel * py + row % py) * p + column % p) * self.slice_size + (row // py) * row_step + column // p

    def slot_map(self) -> torch.Tensor:
        """[C, 8 p, 8 p] position of each map entry."""
        side = SUB * self.phases
        return self.slot(*torch.meshgrid(torch.arange(self.channels), torch.arange(side), torch.arange(side),
                                         indexing="ij"))

    def pack(self, x: torch.Tensor) -> torch.Tensor:
        """Maps [..., C, 8 p, 8 p] -> values [..., size], zero off the image positions."""
        values = torch.zeros(*x.shape[:-3], self.size, dtype=x.dtype, device=x.device)
        values[..., self.slot_map()] = x
        return values

    def pack_channels(self, values) -> torch.Tensor:
        """A per-channel vector (C,) at every image position of its channel."""
        values = torch.as_tensor(values, dtype=torch.float64)
        side = SUB * self.phases
        return self.pack(values[:, None, None].expand(self.channels, side, side))

    def unpack(self, values: torch.Tensor) -> torch.Tensor:
        """Values [..., size] -> maps [..., C, 8 p, 8 p]."""
        return values[..., self.slot_map()]


def on_batch_axes(cls):
    """Lets the NeuJeans op cls take batch axes. Its input is (*own leading axes, *batch axes, slots), with
    own_axes() counting the op's own axes and the slot axis. Each batch entry gives cls's output alone, and the output
    puts that output's own leading axes first, then the batch axes, then the slots."""
    infer, clear = cls.infer_output_shape, cls.forward_clear

    def batch_axes(self, shape):
        return shape[self.own_axes() - 1:-1]

    def infer_output_shape(self, input: HomValue, **kwargs) -> HomValue:
        shape = tuple(input.tensor_shape)
        batch = batch_axes(self, shape)
        if not batch:
            return infer(self, input, **kwargs)
        own = (*shape[:self.own_axes() - 1], shape[-1])
        out = infer(self, input.make_copy(tensor_shape=own, n_axis=len(own) - 1), **kwargs)
        out_shape = (*out.tensor_shape[:-1], *batch, out.tensor_shape[-1])
        return out.make_copy(tensor_shape=out_shape, n_axis=len(out_shape) - 1)

    def forward_clear(self, input):
        batch = batch_axes(self, tuple(input.shape))
        if not batch:
            return clear(self, input)
        n_lead = self.own_axes() - 1
        # (*batch, *own leading axes, slots), one entry per row of the first axis
        entries = input.movedim(tuple(range(n_lead)), tuple(range(len(batch), len(batch) + n_lead)))
        outs = torch.stack([clear(self, x) for x in entries.reshape(-1, *entries.shape[len(batch):])])
        outs = outs.reshape(*batch, *outs.shape[1:])
        n_out_lead = outs.dim() - len(batch) - 1
        return outs.movedim(tuple(range(len(batch))), tuple(range(n_out_lead, n_out_lead + len(batch))))

    cls.infer_output_shape, cls.forward_clear = infer_output_shape, forward_clear
    return cls


@on_batch_axes
class HomNjConv(HomOp):
    """A convolution with zero padding kernel // 2 and the given stride from a map in NjLayout at p phases to one at
    p / stride, both padded or both dense, from one ciphertext of n_slots values to the output map's.

    data: weight [out_channels, in_channels, kernel, kernel] and bias [out_channels].
    Input: the first n_slots values (natural order) of a map in NjLayout, which hold its first channels; the conv
    reads the first in_channels of them. Output: the out_channels-channel map's values (natural order) in its
    layout's slots_shape: a padded map's 2 n_slots values as two parts, (2, n_slots), or a dense map's n_slots values
    as (n_slots,). The output's size sets the output map's phases. An output position off the image is zero. One
    level; the scale is kept.

    Args:
        dense: The maps are in the dense NjLayout.
        stride: The conv's stride.
    """

    OP_TYPE = HomOpType.NjConv

    def __init__(self, dense: bool = False, stride: int = 1) -> None:
        super().__init__()
        self.dense = dense
        self.stride = stride

    def own_axes(self):
        return 1

    def _output_layout(self, n_slots: int) -> NjLayout:
        """The output map's layout: its out_channels channels fill the slots_shape of n_slots slots."""
        out_channels = self._require_clear_data()[0].shape[0]
        return NjLayout.of_size(out_channels, n_slots if self.dense else 2 * n_slots, self.dense)

    def infer_output_shape(self, input: HomValue, **kwargs) -> HomValue:
        n_slots = input.tensor_shape[-1]
        if input.tensor_shape != (n_slots,):
            raise ValueError(f"HomNjConv takes the first n_slots values of a map as (n_slots,); got "
                             f"{input.tensor_shape}")
        in_channels = self._require_clear_data()[0].shape[1]
        output = self._output_layout(n_slots)
        phases = output.phases * self.stride
        if NjLayout(in_channels, phases, self.dense).size > n_slots:
            raise ValueError(f"HomNjConv reads {in_channels} channels at {phases} phases from {n_slots} values")
        return input.make_copy(tensor_shape=output.slots_shape, n_axis=len(output.slots_shape) - 1)

    def infer_output_level_and_scale(self, input: HomValue, hom_params=None, **kwargs) -> HomValue:
        return infer_optional_modswitch(hom_params, input, with_modswitch=True, rows_budget=None, op_scale_up=None)

    def forward_clear(self, input):
        weight, bias = (tensor.to(input) for tensor in self._require_clear_data())
        n_slots = input.shape[-1]
        out_channels, in_channels, kernel, _ = weight.shape
        output = self._output_layout(n_slots)
        phases = output.phases * self.stride
        # the channels that the first n_slots values hold
        x = NjLayout(n_slots // NjLayout(1, phases, self.dense).size, phases, self.dense).unpack(input)[:in_channels]
        y = functional.conv2d(x[None], weight, bias, stride=self.stride, padding=kernel // 2)[0]
        return output.pack(y).reshape(output.slots_shape)
