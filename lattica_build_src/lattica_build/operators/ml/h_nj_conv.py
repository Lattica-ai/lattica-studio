"""See `operators/ml/README.md` for usage details."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.params.level_and_scale_tracing import infer_optional_modswitch
from lattica_build.serialization.hom_op_pb2 import HomOpType

SLICE = 128        # values per slice
SUB = 8            # pixels in a row of a slice's sub-image
# BITREV[k]: k with its log2(SLICE) bits reversed
BITREV = torch.tensor([int(f"{k:0{SLICE.bit_length() - 1}b}"[::-1], 2) for k in range(SLICE)])


def bit_reverse_slices(values: torch.Tensor) -> torch.Tensor:
    """Values [..., n] with the positions inside every SLICE-value slice bit-reversed: natural order to S1 order and
    back (the permutation is its own inverse)."""
    return values.reshape(*values.shape[:-1], -1, SLICE)[..., BITREV].reshape(values.shape)


@dataclass(frozen=True)
class NjLayout:
    """A (C, 8 p, 8 p) map as slices of SLICE values, p = phases, padded or dense.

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

    The values are in natural order: coefficient k of slice s at position s * SLICE + k. A bootstrap holds them in S1
    order, bit_reverse_slices of the natural order."""

    channels: int
    phases: int
    pad: int = 1
    dense: bool = False

    def __post_init__(self):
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
        channels than its entry asks for."""
        slots = max(cls(channels, phases, pad, dense).slots_shape[-1] for channels, phases in maps)
        slots = 1 << (slots - 1).bit_length()
        return [cls.of_size(slots if dense else 2 * slots, phases, pad, dense) for _, phases in maps]

    @property
    def row(self) -> int:
        """The coefficient distance between two rows of a sub-image."""
        return SUB if self.dense else SUB + self.pad

    @property
    def size(self) -> int:
        return self.channels * self.phases ** 2 * SLICE // (2 if self.dense else 1)

    @property
    def slots_shape(self) -> tuple[int, ...]:
        """The shape of the map's values as ciphertexts hold them: x and y for a padded map, one for a dense one."""
        return (self.size,) if self.dense else (2, self.size // 2)

    def slot(self, channel, row, column):
        """The position of each (channel, row, column); takes ints or index arrays, numpy or torch."""
        p = self.phases
        py = p // 2 if self.dense else p
        return ((channel * py + row % py) * p + column % p) * SLICE + (row // py) * self.row + column // p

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


class HomNjConv(HomOp):
    """A convolution with zero padding kernel // 2 and stride 1 between two maps in NjLayout at `phases` phases, both
    padded or both dense, from one ciphertext of n_slots values to the output map's.

    data: weight [out_channels, in_channels, kernel, kernel], kernel odd, and bias [out_channels].
    Input: the first n_slots values (natural order) of a map in NjLayout, which hold its first channels; the conv
    reads the first in_channels of them. Output: the values (natural order) of the map that fills its layout's
    slots_shape of n_slots slots: a padded map's 2 n_slots values as two parts, (2, n_slots), or a dense map's n_slots
    values as (n_slots,). Its first out_channels channels are the conv's and the others are zero, as is an output
    position off the image. One level; the scale is kept.

    Args:
        phases: The maps' phases.
        pad: The layouts' pad (NjLayout).
        dense: The maps are in the dense NjLayout.
    """

    OP_TYPE = HomOpType.NjConv

    def __init__(self, phases: int, pad: int = 1, dense: bool = False) -> None:
        super().__init__()
        self.phases = phases
        self.pad = pad
        self.dense = dense

    def _layouts(self, n_slots: int) -> tuple[NjLayout, NjLayout]:
        """The layout of the channels that the input's n_slots values hold, and the output map's."""
        source = NjLayout.of_size(n_slots, self.phases, self.pad, self.dense)
        output = NjLayout.of_size(n_slots if self.dense else 2 * n_slots, self.phases, self.pad, self.dense)
        out_channels, in_channels = self._require_clear_data()[0].shape[:2]
        if in_channels > source.channels or out_channels > output.channels:
            raise ValueError(f"HomNjConv reads {in_channels} channels and outputs {out_channels} at {self.phases} "
                             f"phases; {n_slots} values hold {source.channels}, and the output map "
                             f"{output.channels}")
        return source, output

    def infer_output_shape(self, input: HomValue, **kwargs) -> HomValue:
        n_slots = input.tensor_shape[-1]
        if input.tensor_shape != (n_slots,):
            raise ValueError(f"HomNjConv takes the first n_slots values of a map as (n_slots,); got "
                             f"{input.tensor_shape}")
        _, output = self._layouts(n_slots)
        return input.make_copy(tensor_shape=output.slots_shape, n_axis=len(output.slots_shape) - 1)

    def infer_output_level_and_scale(self, input: HomValue, hom_params=None, **kwargs) -> HomValue:
        return infer_optional_modswitch(hom_params, input, with_modswitch=True, rows_budget=None, op_scale_up=None)

    def forward_clear(self, input):
        weight, bias = (tensor.to(input) for tensor in self._require_clear_data())
        source, output = self._layouts(input.shape[-1])
        x = source.unpack(input)[:weight.shape[1]]
        y = functional.conv2d(x[None], weight, bias, padding=weight.shape[-1] // 2)[0]
        return output.pack(y).reshape(output.slots_shape)
