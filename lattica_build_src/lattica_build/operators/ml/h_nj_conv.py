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
SUB = 8            # a slice holds an SUB x SUB sub-image
# BITREV[k]: k with its log2(SLICE) bits reversed
BITREV = torch.tensor([int(f"{k:0{SLICE.bit_length() - 1}b}"[::-1], 2) for k in range(SLICE)])


def bit_reverse_slices(values: torch.Tensor) -> torch.Tensor:
    """Values [..., n] with the positions inside every SLICE-value slice bit-reversed: natural order to S1 order and
    back (the permutation is its own inverse)."""
    return values.reshape(*values.shape[:-1], -1, SLICE)[..., BITREV].reshape(values.shape)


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
        # a sub-image with its zeros is SUB + pad rows of SUB + pad coefficients
        if (SUB + self.pad) ** 2 > SLICE:
            raise ValueError(f"a slice of {SLICE} values holds a sub-image with at most "
                             f"{math.isqrt(SLICE) - SUB} zeros after each row; got pad {self.pad}")

    @classmethod
    def of_size(cls, channels: int, size: int, pad: int = 1) -> "NjLayout":
        """The layout of a map of `channels` channels in `size` values."""
        layout = cls(channels, math.isqrt(size // (channels * SLICE)), pad)
        if layout.size != size:
            raise ValueError(f"{size} values do not hold {channels} channels at a whole number of phases")
        return layout

    @property
    def row(self) -> int:
        """The coefficient distance between two rows of a sub-image."""
        return SUB + self.pad

    @property
    def size(self) -> int:
        return self.channels * self.phases ** 2 * SLICE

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


class HomNjConv(HomOp):
    """A convolution with zero padding kernel // 2 and stride 1 between two maps in NjLayout of the same phases,
    from one ciphertext of n_slots values to two.

    data: weight [out_channels, in_channels, kernel, kernel], kernel odd, and bias [out_channels].
    Input: the first n_slots values (natural order) of a map in NjLayout, which hold its first channels; the conv
    reads the first in_channels of them. Output: the out_channels-channel map's 2 n_slots values (natural order) as
    two parts, (2, n_slots), so the maps have p phases with out_channels p**2 SLICE = 2 n_slots. An output position
    off the image is zero. One level; the scale is kept.

    Args:
        pad: The layouts' pad (NjLayout).
    """

    OP_TYPE = HomOpType.NjConv

    def __init__(self, pad: int = 1) -> None:
        super().__init__()
        self.pad = pad

    def infer_output_shape(self, input: HomValue, **kwargs) -> HomValue:
        n_slots = input.tensor_shape[-1]
        if input.tensor_shape != (n_slots,):
            raise ValueError(f"HomNjConv takes the first n_slots values of a map as (n_slots,); got "
                             f"{input.tensor_shape}")
        out_channels, in_channels = self._require_clear_data()[0].shape[:2]
        phases = NjLayout.of_size(out_channels, 2 * n_slots, self.pad).phases
        if NjLayout(in_channels, phases, self.pad).size > n_slots:
            raise ValueError(f"HomNjConv reads {in_channels} channels at {phases} phases from {n_slots} values")
        return input.make_copy(tensor_shape=(2, n_slots), n_axis=1)

    def infer_output_level_and_scale(self, input: HomValue, hom_params=None, **kwargs) -> HomValue:
        return infer_optional_modswitch(hom_params, input, with_modswitch=True, rows_budget=None, op_scale_up=None)

    def forward_clear(self, input):
        weight, bias = (tensor.to(input) for tensor in self._require_clear_data())
        n_slots = input.shape[-1]
        out_channels, in_channels, kernel, _ = weight.shape
        output = NjLayout.of_size(out_channels, 2 * n_slots, self.pad)
        source = NjLayout(n_slots // (output.phases ** 2 * SLICE), output.phases, self.pad)
        x = source.unpack(input)[:in_channels]
        y = functional.conv2d(x[None], weight, bias, padding=kernel // 2)[0]
        return output.pack(y).reshape(2, n_slots)
