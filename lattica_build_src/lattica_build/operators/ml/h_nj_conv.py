"""See `operators/ml/README.md` for usage details."""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.params.level_and_scale_tracing import infer_optional_modswitch
from lattica_build.serialization.hom_op_pb2 import HomOpType

SLICE = 128        # values per slice
SUB = 8            # pixels in a row of a slice's sub-image
ROW = SUB + 1      # the coefficient distance between two rows of the sub-image in the padded layout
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
    i * ROW + j, and zeros at the other coefficients: a zero after each row of 8, then a zero tail. A 3 x 3
    convolution reads a sub-image one row or column beyond its edges, which lands on these zeros: the convolution's
    zero padding. The map's values fill a ciphertext's slots twice, as x + i y.

    Dense (p even): C p**2 / 2 slices, with p / 2 phases along y. Slice (c p / 2 + a) p + b holds the sub-image
    X[c, (p / 2) i + a, p j + b] (i < 16, j < 8) at coefficient 8 i + j: every coefficient is a pixel, and the map's
    values fill the real parts of a ciphertext's slots. A 3 x 3 convolution's read past a row's end lands on the
    first pixel p / 2 rows down, and a read before a row's start on the last pixel p / 2 rows up; a read above or
    below the image is zero.

    The values are in natural order: coefficient k of slice s at position s * SLICE + k. A bootstrap holds them in S1
    order, bit_reverse_slices of the natural order."""

    channels: int
    phases: int
    dense: bool = False

    @property
    def size(self) -> int:
        return self.channels * self.phases ** 2 * SLICE // (2 if self.dense else 1)

    @property
    def slots_shape(self) -> tuple[int, ...]:
        """The shape of the map's values as ciphertexts hold them: x and y for a padded map, one for a dense one."""
        return (self.size,) if self.dense else (2, self.size // 2)

    def slot_map(self) -> torch.Tensor:
        """[C, 8 p, 8 p] position of each map entry."""
        p, side = self.phases, SUB * self.phases
        py, row_step = (p // 2, SUB) if self.dense else (p, ROW)
        channel, row, column = torch.meshgrid(torch.arange(self.channels), torch.arange(side), torch.arange(side),
                                              indexing="ij")
        return ((channel * py + row % py) * p + column % p) * SLICE + (row // py) * row_step + column // p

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
    """A convolution with zero padding kernel // 2 and the given stride from a map in NjLayout(., phases, dense) to one
    in NjLayout(., phases // stride, dense), from one ciphertext of n_slots values to the output map's.

    Input: the first n_slots values (natural order) of a map in the layout, which hold its first channels; the conv
    reads the first in_channels of them. Output: the out_channels-channel map's values (natural order) in its
    layout's slots_shape: two parts (2, n_slots) for a padded layout, (n_slots,) for a dense one. An output position
    off the image is zero.
    data: weight [out_channels, in_channels, kernel, kernel] and bias [out_channels]. One level; the scale is kept.

    Args:
        in_channels: Channels the conv reads.
        out_channels: Channels of the output map.
        kernel: Kernel size.
        phases, dense: The input map's NjLayout.
        stride: The conv's stride.
    """

    OP_TYPE = HomOpType.NjConv

    def __init__(self, in_channels: int, out_channels: int, kernel: int, phases: int, dense: bool = False,
                 stride: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel = kernel
        self.phases = phases
        self.dense = dense
        self.stride = stride

    def own_axes(self):
        return 1

    def infer_output_shape(self, input: HomValue, **kwargs) -> HomValue:
        n_slots = input.tensor_shape[-1]
        shape = NjLayout(self.out_channels, self.phases // self.stride, self.dense).slots_shape
        if input.tensor_shape != (n_slots,) or shape[-1] != n_slots \
                or NjLayout(self.in_channels, self.phases, self.dense).size > n_slots:
            raise ValueError(f"HomNjConv maps {self.in_channels} channels of {n_slots} values to {self.out_channels} "
                             f"channels of {shape} values at {self.phases} phases; the input is {input.tensor_shape}")
        return input.make_copy(tensor_shape=shape, n_axis=len(shape) - 1)

    def infer_output_level_and_scale(self, input: HomValue, hom_params=None, **kwargs) -> HomValue:
        return infer_optional_modswitch(hom_params, input, with_modswitch=True, rows_budget=None, op_scale_up=None)

    def forward_clear(self, input):
        weight, bias = (tensor.to(input) for tensor in self._require_clear_data())
        n_slots = input.shape[-1]
        out = NjLayout(self.out_channels, self.phases // self.stride, self.dense)
        channels = n_slots // NjLayout(1, self.phases, self.dense).size
        x = NjLayout(channels, self.phases, self.dense).unpack(input)[:self.in_channels]
        y = functional.conv2d(x[None], weight, bias, stride=self.stride, padding=self.kernel // 2)[0]
        return out.pack(y).reshape(out.slots_shape)
