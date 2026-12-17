"""See `operators/ml/README.md` for usage details."""

import math
from dataclasses import dataclass

import torch

from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.ml.h_conv import HomSlotConv
from lattica_build.serialization.hom_op_pb2 import HomOpType

SLICE = 128        # values per slice
SUB = 8            # a slice holds an SUB x SUB sub-image
# BITREV[k]: k with its log2(SLICE) bits reversed
BITREV = torch.tensor([int(f"{k:0{SLICE.bit_length() - 1}b}"[::-1], 2) for k in range(SLICE)])


def bit_reverse_slices(values: torch.Tensor) -> torch.Tensor:
    """Values [..., n] with the positions inside every SLICE-value slice bit-reversed: natural order to S1 order and
    back (the permutation is its own inverse)."""
    return values.reshape(*values.shape[:-1], -1, SLICE)[..., BITREV].reshape(values.shape)


def check_fills_slot_period(name: str, input: HomValue) -> None:
    """Raises unless the input's slot axis, its last one, holds exactly one slot period. With fewer values the
    ciphertext holds zeros in the rest of the period, while the op lays its maps out as if the axis repeated."""
    if input.n_slots is not None and input.n_slots != input.tensor_shape[-1]:
        raise ValueError(f"{name} takes an input that fills its slot period; got {input.tensor_shape[-1]} values in a "
                         f"period of {input.n_slots} slots")


@dataclass(frozen=True)
class NjLayout:
    """A (C, 8 p, 8 p) map as C p**2 slices of SLICE values, p = phases. Slice (c p + a) p + b holds the sub-image
    X[c, p i + a, p j + b] (i, j < 8) at coefficient i * row + j, row = 8 + pad, and zeros at the other coefficients:
    pad zeros after each row of 8, then a zero tail of at least pad rows. A convolution whose kernel reaches r pixels
    from its center reads a sub-image ceil(r / p) rows and columns beyond its edges. When that is at most pad, the
    reads land on these zeros: the convolution's zero padding.

    The values are in natural order: coefficient k of slice s at position s * SLICE + k. A bootstrap holds them in S1
    order, bit_reverse_slices of the natural order."""

    channels: int
    phases: int
    pad: int = 1

    def __post_init__(self):
        # A map's C p**2 slices fill whole ciphertexts, whose slot counts are powers of two.
        if self.phases < 1 or self.phases & (self.phases - 1):
            raise ValueError(f"NjLayout takes a power of two as its phases, a map side of {SUB} times one; got "
                             f"{self.phases} phases")
        # a sub-image with its zeros is SUB + pad rows of SUB + pad coefficients
        if (SUB + self.pad) ** 2 > SLICE:
            raise ValueError(f"a slice of {SLICE} values holds a sub-image with at most "
                             f"{math.isqrt(SLICE) - SUB} zeros after each row; got pad {self.pad}")

    @classmethod
    def of_size(cls, size: int, phases: int, pad: int = 1) -> "NjLayout":
        """The layout at `phases` phases of the channels that `size` values hold."""
        channels, rest = divmod(size, cls(1, phases, pad).size)
        if rest or not channels:
            raise ValueError(f"{size} values do not hold whole channels at {phases} phases")
        return cls(channels, phases, pad)

    @classmethod
    def fitting(cls, maps, pad: int = 1) -> list["NjLayout"]:
        """The layouts of maps that share one size, one per (channels, phases) in `maps`. Each has 2 n values, with n
        the smallest power of two for which every map's channels fit, so a map may hold more channels than its
        entry asks for. n is at least SLICE: a map's two halves are whole slices."""
        slots = max(SLICE, *(cls(channels, phases, pad).size // 2 for channels, phases in maps))
        slots = 1 << (slots - 1).bit_length()
        return [cls.of_size(2 * slots, phases, pad) for _, phases in maps]

    @classmethod
    def of_map(cls, channels: int, height: int, width: int, pad: int = 1) -> "NjLayout":
        """The layout of a (channels, height, width) map."""
        if height != width or height % SUB:
            raise ValueError(f"NjLayout holds square maps whose side is a multiple of {SUB}; got {height} x {width}")
        return cls(channels, height // SUB, pad)

    @property
    def row(self) -> int:
        """The coefficient distance between two rows of a sub-image."""
        return SUB + self.pad

    @property
    def size(self) -> int:
        return self.channels * self.phases ** 2 * SLICE

    @property
    def height(self) -> int:
        return SUB * self.phases

    @property
    def width(self) -> int:
        return SUB * self.phases

    def conv_output(self, channels: int, output_hw, n_slots: int) -> "NjLayout":
        """The layout of a conv's (channels, *output_hw) output: the smallest map that holds the channels in whole
        ciphertexts of n_slots slots."""
        needed = NjLayout.of_map(channels, *output_hw, self.pad)
        return NjLayout.of_size(-(-needed.size // n_slots) * n_slots, needed.phases, self.pad)

    def slot(self, channel, row, column):
        """The position of each (channel, row, column); takes ints or index arrays, numpy or torch."""
        p = self.phases
        return ((channel * p + row % p) * p + column % p) * SLICE + (row // p) * self.row + column // p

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


class HomNjConv(HomSlotConv):
    """A convolution between two maps in NjLayout, in the slot domain (HomSlotConv).

    Input: a ciphertext of n slots whose first values are the input map's, in natural order: (n,).
    Output: the values, in natural order, of the smallest map that holds the conv's channels in whole ciphertexts of
    n slots: (n,) for one ciphertext, (parts, n) for several, when no single ciphertext holds the map. A map that one
    ciphertext holds takes its input at the map's size. The map's first out_channels channels are the conv's and the
    others are zero, as is an output position off the image. One level; the scale is kept.

    Args:
        pad: The layouts' pad (NjLayout). The other arguments are HomSlotConv's.
    """

    OP_TYPE = HomOpType.NjConv

    def __init__(self, kernel_shape, image_hw, stride=(1, 1), padding=(0, 0), dilation=(1, 1),
                 with_modswitch: bool = True, bias: bool = False, pad: int = 1, groups: int = 1) -> None:
        super().__init__(kernel_shape, image_hw, stride, padding, dilation, with_modswitch, bias, groups)
        self.pad = pad

    def _layouts(self, n_slots: int) -> tuple[NjLayout, NjLayout]:
        """The layout of the input's channels, in a ciphertext of n_slots slots, and the output map's."""
        source = NjLayout.of_map(self.in_channels, *self.image_hw, self.pad)
        if source.size > n_slots:
            raise ValueError(f"HomNjConv reads a map of {source.size} values from {n_slots}")
        return source, source.conv_output(self.out_channels, self.output_hw, n_slots)

    def infer_output_shape(self, input: HomValue, internal_n=None, **kwargs) -> HomValue:
        check_fills_slot_period("HomNjConv", input)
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
