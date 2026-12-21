"""See `operators/ml/README.md` for usage details."""

import functools
import itertools
import math
from dataclasses import dataclass

import torch

from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.ml.h_conv import HomSlotConv
from lattica_build.serialization.hom_op_pb2 import HomOpType

SLICE = 128        # values per slice, except in a dense map's 64-value slices (NjLayout.slice_size)
SUB = 8            # pixels in a row of a slice's sub-image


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
    i * row + j, row = 8 + pad, and zeros at the other coefficients: pad zeros after each row of 8, then a zero tail
    of at least pad rows. A convolution whose kernel reaches r pixels from its center reads a sub-image ceil(r / p)
    rows and columns beyond its edges. When that is at most pad, the reads land on these zeros: the convolution's
    zero padding. The map's values fill a ciphertext's slots twice, as x + i y.

    Dense (p even): C p**2 / 2 slices, with p / 2 phases along y. Slice (c p / 2 + a) p + b holds the sub-image
    X[c, (p / 2) i + a, p j + b] (i < 16, j < 8) at coefficient 8 i + j: every coefficient is a pixel, the layout has
    no zeros and pad does not apply, and the map's values fill the real parts of a ciphertext's slots. A
    convolution's read k columns past a row's end lands on column k - 1 of the row p / 2 rows down, and a read k
    columns before a row's start on column 8 p - k of the row p / 2 rows up; a read above or below the image is
    zero.

    Dense at an odd p: slices of 64 values, p phases along each axis, C p**2 slices. Slice (c p + a) p + b holds the
    8 x 8 sub-image X[c, p i + a, p j + b] at coefficient 8 i + j; a convolution's reads past a row's ends land as
    above, on the row p rows down or up. slice_size can also be set to 64 for a dense map at an even p, which then has
    this form too.

    The values are in natural order: coefficient k of slice s at position s * slice_size + k. A bootstrap holds them
    in S1 order, bit_reverse_slices of the natural order."""

    channels: int
    phases: int
    pad: int = 1
    dense: bool = False
    slice_size: int | None = None   # None: 64 for a dense map at an odd phase count, else SLICE

    def __post_init__(self):
        # A map's C p**2 slices fill whole ciphertexts, whose slot counts are powers of two.
        if self.phases < 1 or self.phases & (self.phases - 1):
            raise ValueError(f"NjLayout takes a power of two as its phases, a map side of {SUB} times one; got "
                             f"{self.phases} phases")
        if self.slice_size is None:
            object.__setattr__(self, "slice_size", SUB * SUB if self.dense and self.phases % 2 else SLICE)
        # a padded sub-image with its zeros is SUB + pad rows of SUB + pad coefficients
        if (SUB + self.pad) ** 2 > SLICE:
            raise ValueError(f"a slice of {SLICE} values holds a sub-image with at most "
                             f"{math.isqrt(SLICE) - SUB} zeros after each row; got pad {self.pad}")

    @classmethod
    def of_size(cls, size: int, phases: int, pad: int = 1, dense: bool = False) -> "NjLayout":
        """The layout, padded or dense, at `phases` phases of the channels that `size` values hold."""
        channels, rest = divmod(size, cls(1, phases, pad, dense).size)
        if rest or not channels:
            raise ValueError(f"{size} values do not hold whole channels at {phases} phases")
        return cls(channels, phases, pad, dense)

    @classmethod
    def fitting(cls, maps, pad: int = 1, dense: bool = False) -> list["NjLayout"]:
        """The layouts of maps that share one size, one per (channels, phases) in `maps`. Each fills the slots_shape
        of n slots, with n the smallest power of two for which every map's channels fit, so a map may hold more
        channels than its entry asks for. A padded map's n is at least SLICE: its two halves are whole slices."""
        slots = max(cls(channels, phases, pad, dense).slots_shape[-1] for channels, phases in maps)
        if not dense:
            slots = max(slots, SLICE)
        slots = 1 << (slots - 1).bit_length()
        return [cls.of_size(slots if dense else 2 * slots, phases, pad, dense) for _, phases in maps]

    @classmethod
    def of_map(cls, channels: int, height: int, width: int, pad: int = 1, dense: bool = False) -> "NjLayout":
        """The layout, padded or dense, of a (channels, height, width) map."""
        if height != width or height % SUB:
            raise ValueError(f"NjLayout holds square maps whose side is a multiple of {SUB}; got {height} x {width}")
        return cls(channels, height // SUB, pad, dense)

    @property
    def row(self) -> int:
        """The coefficient distance between two rows of a sub-image."""
        return SUB if self.dense else SUB + self.pad

    @property
    def size(self) -> int:
        return self.channels * self.phases ** 2 * (SUB * SUB if self.dense else SLICE)

    @property
    def slots_shape(self) -> tuple[int, ...]:
        """The shape of the map's values as ciphertexts hold them: x and y for a padded map, one for a dense one."""
        return (self.size,) if self.dense else (2, self.size // 2)

    @property
    def height(self) -> int:
        return SUB * self.phases

    @property
    def width(self) -> int:
        return SUB * self.phases

    def conv_output(self, channels: int, output_hw, n_slots: int) -> "NjLayout":
        """The layout of a conv's (channels, *output_hw) output: the smallest map that holds the channels in whole
        ciphertexts of n_slots slots."""
        needed = NjLayout.of_map(channels, *output_hw, self.pad, self.dense)
        return NjLayout.of_size(-(-needed.size // n_slots) * n_slots, needed.phases, self.pad, self.dense)

    def slot(self, channel, row, column):
        """The position of each (channel, row, column); takes ints or index arrays, numpy or torch."""
        p = self.phases
        py = SUB * SUB * p // self.slice_size if self.dense else p
        return ((channel * py + row % py) * p + column % p) * self.slice_size + (row // py) * self.row + column // p

    def slot_map(self) -> torch.Tensor:
        """[C, 8 p, 8 p] position of each map entry."""
        side = SUB * self.phases
        return self.slot(*torch.meshgrid(torch.arange(self.channels), torch.arange(side), torch.arange(side),
                                         indexing="ij"))

    def pack(self, x: torch.Tensor) -> torch.Tensor:
        """Maps [..., channels, 8 p, 8 p] of the layout's first channels -> values [..., size], zero at the other
        channels and off the image positions."""
        values = torch.zeros(*x.shape[:-3], self.size, dtype=x.dtype, device=x.device)
        values[..., self.slot_map()[:x.shape[-3]]] = x
        return values

    def pack_channels(self, values) -> torch.Tensor:
        """A vector with one entry per channel, for the layout's first channels, at every image position of its
        channel."""
        values = torch.as_tensor(values, dtype=torch.float64)
        side = SUB * self.phases
        return self.pack(values[:, None, None].expand(len(values), side, side))

    def unpack(self, values: torch.Tensor) -> torch.Tensor:
        """Values [..., size] -> maps [..., C, 8 p, 8 p]."""
        return values[..., self.slot_map()]

    def guard_pixels(self, kernel: int, stride: int) -> torch.Tensor:
        """[8 p, 8 p] bool, for a dense map: the pixels that a kernel x kernel convolution of this stride, with
        padding kernel // 2, moves past an end of their slice, onto the guard. With py the phases along y, the
        convolution's tap (dy, dx) takes output slice (c, d) from input slice (a, b) moved by si rows and sj columns,
        where stride c + dy = py si + a and stride d + dx = p sj + b: coefficient k of the input slice lands on
        k - (row si + sj), which is past an end of the slice when it is not one of its coefficients."""
        p = self.phases
        py = SUB * SUB * p // self.slice_size
        leaves = torch.zeros(py, p, self.slice_size, dtype=torch.bool)
        coefficients = torch.arange(self.slice_size)
        taps = range(-(kernel // 2), kernel // 2 + 1)
        for c, d, dy, dx in itertools.product(range(py // stride), range(p // stride), taps, taps):
            si, a = divmod(stride * c + dy, py)
            sj, b = divmod(stride * d + dx, p)
            landing = coefficients - (si * self.row + sj)
            leaves[a, b] |= (landing < 0) | (landing >= self.slice_size)
        row, column = torch.meshgrid(torch.arange(self.height), torch.arange(self.width), indexing="ij")
        return leaves[row % py, column % p, (row // py) * SUB + column // p]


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
class HomNjConv(HomSlotConv):
    """A convolution between two maps in NjLayout, both padded or both dense, in the slot domain (HomSlotConv).

    Input: a ciphertext of n slots whose first values are the input map's, in natural order: (n,).
    Output: the values, in natural order, of the smallest map that holds the conv's channels in whole ciphertexts of
    n slots: (n,) for one ciphertext, (parts, n) for several, when no single ciphertext holds the map. A map that one
    ciphertext holds takes its input at the map's size. The map's first out_channels channels are the conv's and the
    others are zero, as is an output position off the image. One level; the scale is kept.

    Args:
        pad: The layouts' pad (NjLayout).
        dense: The maps are in the dense NjLayout. The other arguments are HomSlotConv's.
    """

    OP_TYPE = HomOpType.NjConv

    def __init__(self, kernel_shape, image_hw, stride=(1, 1), padding=(0, 0), dilation=(1, 1),
                 with_modswitch: bool = True, bias: bool = False, pad: int = 1, dense: bool = False,
                 groups: int = 1) -> None:
        super().__init__(kernel_shape, image_hw, stride, padding, dilation, with_modswitch, bias, groups)
        self.pad = pad
        self.dense = dense

    def own_axes(self):
        return 1

    def _layouts(self, n_slots: int) -> tuple[NjLayout, NjLayout]:
        """The layout of the input's channels, in a ciphertext of n_slots slots, and the output map's."""
        source = NjLayout.of_map(self.in_channels, *self.image_hw, self.pad, self.dense)
        if source.size > n_slots:
            raise ValueError(f"HomNjConv reads a map of {source.size} values from {n_slots}")
        return source, source.conv_output(self.out_channels, self.output_hw, n_slots)

    def infer_output_shape(self, input: HomValue, internal_n=None, **kwargs) -> HomValue:
        n_slots = input.tensor_shape[-1]
        if input.tensor_shape != (n_slots,):
            raise ValueError(f"HomNjConv takes the ciphertext that holds its input map as (n_slots,); got "
                             f"{input.tensor_shape}")
        _, output = self._layouts(n_slots)
        if output.size == n_slots:
            return input.make_copy()
        if internal_n is not None and output.size <= internal_n:
            raise ValueError(f"one ciphertext holds the output map's {output.size} values: give the input at "
                             f"{output.size} slots; got {n_slots}")
        return input.make_copy(tensor_shape=(output.size // n_slots, n_slots), n_axis=1)

    def forward_clear(self, input):
        n_slots = input.shape[-1]
        source, output = self._layouts(n_slots)
        y = self._clear_conv2d(source.unpack(input)[None], stride=self.stride, padding=self.padding)[0]
        values = output.pack(y)
        return values if output.size == n_slots else values.reshape(-1, n_slots)
