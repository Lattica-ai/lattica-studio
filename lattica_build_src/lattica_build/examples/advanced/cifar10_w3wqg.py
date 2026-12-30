"""A CIFAR-10 network with one bootstrap at N = 2**15, trained for this pipeline with per-channel degree-4 activations.
A conv of 16 channels on the 32 x 32 image (the stem), with a plus-shaped kernel: the center row and column of a 3 x 3
kernel. Then three 3 x 3 conv layers: 64 channels at 16 x 16 (stride 2, in 16 groups: output channel o reads input
channel o // 4), then 256 at 8 x 8 (stride 2, then 1). Each conv has batch norm, and all but layer 3's an activation.
Layer 3 feeds a spectrum head: per channel c, its 8 x 8 map and its guard form the slice polynomial Z_c(Y) of 64
coefficients with Y**64 = i, and the head is linear in |Z_c(y)|**2 / 64 at the 64 roots y of Y**64 = i, with a batch
norm per feature that folds into its weights.

The client packs one copy of the image per color and stem tap, shifted by the tap (tap_copies), so the stem's conv is a
1 x 1 conv of the copies. The stem and layer 1 run on the fresh input's levels: the stem's conv and activation, then
layer 1's conv (in the slot domain, zero padding) and activation, then one SlotsToCoefs with layer 2's conv as its tail,
which runs S1 in one level. Layer 2's activation runs after the bootstrap's EvalMod, and layer 3's conv in the
bootstrap's SlotsToCoefs, which runs only S1: that leaves Z_c at S1's points in the slots, slot 64 c + t holding
Z_c(z_t) with z_t = exp(2 pi i 5**t / 256). The head is then v * conj(v), one product, and a HomLinear, and the
bootstrap keeps two levels for them. Single decrypts the linear output at its product scale.

All the maps are in the dense layout. Layers 2 and 3's 8 x 8 maps are in 64-value slices, one channel per slice.
Layer 2's fills the real parts of the ring's slots, so the bootstrap keeps only the real parts. Their convs read past
a row's end the first pixel of the next row (1 image row down at 8 x 8, 2 rows down for layer 2's stride-2 reads of
layer 1's map). Layer 2's read above or below the map is zero, and layer 3's lands on the guard (_wrap). Layer 2's
conv reads layer 1's map with the pixels zeroed that it would move onto the guard (GUARD_PIXELS), so its own map has
no guard; the network is trained with these convs."""
import dataclasses
import json
import math

import torch

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.examples.advanced import resnet20
from lattica_build.examples.advanced.resnet20 import DATA, Relus
from lattica_build.operators.arithmetic.h_const_add import HomConstAdd
from lattica_build.operators.arithmetic.h_const_mul import HomConstMul
from lattica_build.operators.arithmetic.h_mul import HomMul
from lattica_build.operators.fhe.h_fused_bootstrap import HomFusedBootstrap
from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs
from lattica_build.operators.ml.h_conv import HomConvBase
from lattica_build.operators.ml.h_linear import HomLinear
from lattica_build.operators.ml.h_nj_conv import HomNjConv, NjLayout
from lattica_build.operators.polynomials.h_poly_eval_elementwise import HomPolyEvalElementwise
from lattica_build.operators.shape.h_slice import HomSlice
from lattica_build.operators.slots.h_conj import HomConj
from lattica_build.params.bootstrapping_params import LOW_PRECISION

# Per conv, its output channels and stride: the stem's, then layers 1 to 3
CONVS = ((16, 1), (64, 2), (256, 2), (256, 1))
# The stem kernel's taps (dy, dx): the center row and column of its 3 x 3 kernel, whose corners are zero
STEM_TAPS = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0))
# The groups of layer 1's conv
GROUPS = 16
# The map of each activation, the stem's first
LAYOUTS = (NjLayout(16, 4, dense=True), NjLayout(64, 2, dense=True), NjLayout(256, 1, dense=True))
# The activation positions of Relus, the stem's first
NAMES = ("stem", "L1", "L2")
# The activations with no bootstrap before them
LEVELED = (0, 1)
# The values of a slice of layers 2 and 3's maps
SLICE = 64
# The pixels of layer 1's map that layer 2's conv, which reads it in slices of SLICE values, would move onto the guard
GUARD_PIXELS = NjLayout(CONVS[1][0], LAYOUTS[1].phases, dense=True, slice_size=SLICE).guard_pixels(3, CONVS[2][1])
# Layer 3's conv is scaled down by SHRINK, so that v * conj(v) at the bootstrap output's scale leaves the head's sums
# room in the modulus. The head's weights take SHRINK**2 back. Single keeps the product scale
# HEAD_SCALE times that of v * conj(v). The batched graph rescales before gathering the logits.
SHRINK = 2.0 ** -8
HEAD_SCALE = 2 ** 18


def _chebyshev(x, coefs):
    """sum_k coefs[c, k] T_k(x) on a map x [..., C, H, W]."""
    terms = [torch.ones_like(x), x]
    for _ in range(2, coefs.shape[1]):
        terms.append(2 * x * terms[-1] - terms[-2])
    return sum(coefs[:, k, None, None] * terms[k] for k in range(coefs.shape[1]))


def _wrap(x, rows):
    """The map x [n, C, h, w] with one pixel around it as a 3 x 3 conv on the dense layout reads it, complex
    [n, C, h + 2, w + 2]: one column past a row's end is the first pixel `rows` rows down, and one before its start
    the last pixel `rows` rows up. A read that is then above the map is i times the pixel h rows down, and one below
    it -i times the pixel h rows up. These are the reads on the guard: a slice is a polynomial in Y with Y**64 = i,
    so a shift moves a term past the slice's end to its start times i, and one before its start to its end times
    -i."""
    h, w = x.shape[-2:]
    row, col = torch.meshgrid(torch.arange(-1, h + 1), torch.arange(-1, w + 1), indexing="ij")
    row = row + rows * (col == w) - rows * (col == -1)
    factor = torch.ones(row.shape, dtype=torch.complex128)
    factor[row < 0], factor[row >= h] = 1j, -1j
    return x[..., row % h, col % w] * factor


class Net(torch.nn.Module):
    """The network in torch, with the activations the pipeline evaluates: at the stem and layer 1 their series in
    u = delta_c y, and at layer 2 its series in s / s_max, with s = D sin(2 pi u / D) / (2 pi) what EvalMod returns
    (D = 2**log_delta); each divided by delta_c."""

    def __init__(self, relus):
        super().__init__()
        channels = (3,) + tuple(out for out, _ in CONVS)
        # layers 2 and 3's convs read the map that forward pads (_wrap)
        self.convs = torch.nn.ModuleList(
            torch.nn.Conv2d(cin, cout, 3, stride, padding=1 if i < 2 else 0, groups=GROUPS if i == 1 else 1,
                            bias=False)
            for i, (cin, (cout, stride)) in enumerate(zip(channels, CONVS)))
        self.norms = torch.nn.ModuleList(torch.nn.BatchNorm2d(out) for out, _ in CONVS)
        self.head = torch.nn.Module()
        self.head.norm = torch.nn.BatchNorm1d(channels[-1] * SLICE)
        self.head.fc = torch.nn.Linear(channels[-1] * SLICE, 10)
        self.relus = relus

    def forward(self, x):
        x = x.double()
        d = 2.0 ** self.relus.log_delta
        for i, (conv, norm, name) in enumerate(zip(self.convs, self.norms, NAMES)):
            delta = self.relus.deltas[name][:, None, None]
            # A read past a row's end lands as many rows down as the map it reads has phases. The bootstrap after
            # layer 2's conv drops the imaginary parts, which hold its reads on the guard.
            y = norm(conv(x if i in LEVELED else _wrap(x, LAYOUTS[i - 1].phases).real))
            coefs = self.relus.stem if i == 0 else self.relus.blocks[name]
            if i in LEVELED:
                x = _chebyshev(delta * y, coefs) / delta
            else:
                s = d * torch.sin(2 * math.pi * delta * y / d) / (2 * math.pi)
                x = _chebyshev(s / self.relus.s_max, coefs) / delta
            if i == 1:
                x = x * ~GUARD_PIXELS
        # layer 3's map with its guard as the imaginary part: the batch norm scales the guard and shifts only the map
        conv, norm = self.convs[-1], self.norms[-1]
        padded = _wrap(x, LAYOUTS[-1].phases)
        gain = norm.weight / torch.sqrt(norm.running_var + norm.eps)
        z = torch.complex(norm(conv(padded.real)), conv(padded.imag) * gain[:, None, None])
        # points[a, k] = y_a**k, y_a = exp(2 pi i (4 a + 1) / (4 SLICE)) the roots of Y**SLICE = i
        k = torch.arange(SLICE, dtype=torch.float64)
        points = torch.exp(2j * math.pi * (4 * k[:, None] + 1) * k[None, :] / (4 * SLICE))
        power = (z.flatten(2) @ points.T).abs() ** 2 / SLICE
        return self.head.fc(self.head.norm(power.flatten(1)))


def tap_copies(image):
    """An RGB (3, H, W) image as its shifted copies [3 len(STEM_TAPS), H, W]: copy len(STEM_TAPS) c + t is channel c
    shifted by tap t = (dy, dx), so its pixel (y, x) is the image's (y + dy, x + dx), zero off the image. The stem's
    conv of the image is then a 1 x 1 conv of the copies."""
    h, w = image.shape[-2:]
    wide = torch.nn.functional.pad(image, (1, 1, 1, 1))
    return torch.stack([wide[c, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for c in range(3) for dy, dx in STEM_TAPS])


def _activation(relus, name):
    """Activation name's Chebyshev coefficients [C, 5], and the delta per channel that the next layer divides the
    activation's output by. The activation is divided per channel by its x**4 coefficient, so that its T_4 coefficient
    is 1 / 8 in every channel, and the delta takes that factor."""
    coefs, delta = (relus.stem if name == "stem" else relus.blocks[name]), relus.deltas[name]
    lead = 8 * coefs[:, 4]
    coefs = coefs / lead[:, None]
    coefs[:, 4] = 1 / 8
    return coefs, delta / lead


def _fold(weight, norm, delta_out, delta_in):
    """A conv's weight and bias with its batch norm folded in, from delta_in times its input map to delta_out times
    its output, one delta per channel."""
    weight, bias = HomConvBase._fold_batch_norm(weight.detach(), None, norm.running_mean, norm.running_var,
                                                norm.weight.detach(), norm.bias.detach(), norm.eps, delta_out)
    return weight / delta_in[None, :, None, None], bias


def _activation_op(relus, i):
    """Activation i on its layout's values in natural order, and its delta."""
    coefs, delta = _activation(relus, NAMES[i])
    layout = LAYOUTS[i]
    values = torch.stack([layout.pack_channels(coefs[:, k]) for k in range(coefs.shape[1])], dim=-1)
    return HomPolyEvalElementwise(dims=(*layout.slots_shape, coefs.shape[1])).set_data(
        values.reshape(*layout.slots_shape, coefs.shape[1])), delta


def _head(model, pairs=False):
    """The head on v * conj(v), v = SHRINK times Z_c at S1's points: slot 64 c + t holds |Z_c(z_t)|**2 SHRINK**2, and
    z_t is the head's root a = (5**t mod 256 - 1) / 4, exp(2 pi i (4 a + 1) / 256)."""
    norm, fc = model.head.norm, model.head.fc
    gain = norm.weight.detach() / torch.sqrt(norm.running_var + norm.eps)
    weight = fc.weight.detach() * gain
    bias = fc.bias.detach() + fc.weight.detach() @ (norm.bias.detach() - gain * norm.running_mean)
    roots = torch.tensor([(pow(5, t, 4 * SLICE) - 1) // 4 for t in range(SLICE)])
    order = (torch.arange(CONVS[-1][0])[:, None] * SLICE + roots[None, :]).reshape(-1)
    matrix = weight[:, order] / (SLICE * SHRINK ** 2)
    if pairs:
        # The two real power spectra enter as x + i*y. Apply the same bias to both
        # halves and compensate for the factor of two in HomSplitRealImag.
        matrix = matrix / 2
        bias = bias * (0.5 + 0.5j)
    # Single has no further products. Keeping the last prime avoids a rescale and still
    # leaves one word per coefficient. Keep the batch path's scale for its gather.
    # The square and the paired head each consume one 26-bit prime from the 2**28 input.
    scales = {"target_output_scale": 2 ** (2 * 28 - 2 * 26) * HEAD_SCALE} if pairs else {"mul_scale": HEAD_SCALE}
    head = HomLinear(dims=tuple(matrix.shape), with_modswitch=pairs, **scales).set_data(matrix, bias)
    # The matrix is shared across images. Its 15 direct rotations and the three block sums use 44 keys in total.
    head.h_weight.max_rotation_keys = 44
    return head


class _Graph(HomOp):
    def __init__(self, model, s1_levels, pairs=False):
        """pairs: the bootstrap takes two images' maps, x + i y."""
        super().__init__()
        relus = model.relus
        # a bootstrap's input scale, q0 / 2**log_delta, where every conv before a bootstrap puts its output
        message_scale = 2 ** (LOW_PRECISION.eval_mod_scale - relus.log_delta)
        layout = LAYOUTS[0]
        image_hw = (layout.height, layout.width)
        weight, bias = _fold(model.convs[0].weight, model.norms[0], relus.deltas["stem"],
                             torch.ones(3, dtype=torch.float64))
        # the 1 x 1 kernel on tap_copies: tap t = (dy, dx) of color c is copy len(STEM_TAPS) c + t
        kernel = torch.stack([weight[:, c, 1 + dy, 1 + dx] for c in range(3) for dy, dx in STEM_TAPS], dim=1)
        kernel = kernel[:, :, None, None]
        self.stem_conv = HomNjConv(kernel.shape, image_hw, bias=True, dense=layout.dense).set_data(kernel, bias)
        self.stem_act, delta = _activation_op(relus, 0)
        # layer 1's grouped conv as a dense one, zero between the groups
        grouped = model.convs[1].weight.detach()
        outs, per_group = grouped.shape[:2]
        dense = grouped.new_zeros(outs, GROUPS, per_group, 3, 3)
        dense[torch.arange(outs), torch.arange(outs) // (outs // GROUPS)] = grouped
        weight, bias = _fold(dense.reshape(outs, GROUPS * per_group, 3, 3), model.norms[1], relus.deltas["L1"], delta)
        self.conv1 = HomNjConv(weight.shape, image_hw, stride=CONVS[1][1], padding=1, bias=True,
                               dense=layout.dense).set_data(weight, bias)
        self.act1, delta = _activation_op(relus, 1)
        # the stride-2 tail reads layer 1's map in 64-value slices; S1 in one level
        self.slots_to_coefs = HomFusedSlotsToCoefs(
            [{"kind": "conv", "stride": CONVS[2][1]}], (6,), "natural", message_scale, LAYOUTS[1].phases,
            dense=True, guard_free=True).set_data(
            *_fold(model.convs[2].weight, model.norms[2], relus.deltas["L2"], delta))
        coefs, delta = _activation(relus, "L2")
        # layer 3's conv and batch norm, with no activation after them
        weight, bias = _fold(model.convs[3].weight, model.norms[3], torch.ones(CONVS[3][0], dtype=torch.float64),
                             delta)
        # two levels after the tail: the square and the head
        self.bootstrap = HomFusedBootstrap(
            [{"kind": "conv", "stride": CONVS[3][1], "s1_basis": True}], s1_levels, relus.s_max, relus.log_delta,
            LAYOUTS[2].phases, message_scale, dense=True, levels_after=2, pairs=pairs, short_cosine=True).set_data(
            coefs, weight * SHRINK, bias * SHRINK)
        self.conj = HomConj()
        self.square = HomMul()
        self.head = _head(model, pairs=pairs)

    def forward(self, x: HomValue) -> HomValue:
        v = self.bootstrap(self.slots_to_coefs(self.act1(self.conv1(self.stem_act(self.stem_conv(x))))))
        return self.head(self.square(v, self.conj(v)))


class Pipeline(resnet20.Pipeline):
    RELUS = Relus.from_json(DATA / "cifar10_w3wqg.json")
    # S1 of 64-value slices: six stages
    S1_LEVELS = (3, 3)
    WEIGHTS = DATA / "cifar10_w3wqg.pt"

    def _load_model(self):
        model = Net(self.RELUS).double()
        model.load_state_dict(torch.load(self.WEIGHTS, map_location="cpu"))
        model.eval()
        return model

    def build_graph(self):
        return _Graph(self._model, self.S1_LEVELS)

    def build_params(self):
        # The fresh input holds one of EvalMod's primes besides the StC rows. Its first levels drop the StC primes,
        # so it is encrypted at their scale: each squaring in an activation then keeps the scale.
        return dataclasses.replace(super().build_params(), input_eval_primes=1, pt_scale=2 ** 26)

    def build_pipeline(self):
        # v * conj(v) has a zero imaginary part that the graph does not drop, so the logits are complex: the client
        # keeps them as they are, without resnet20's softmax
        self._model = self._load_model()
        scale, shift = resnet20._normalization(self.pack_image)
        pipeline = HomomorphicPipeline(
            client_pre=[HomConstMul(dims=scale.shape).set_data(scale), HomConstAdd(dims=shift.shape).set_data(shift)],
            hom=self.build_graph(),
            client_post=[HomSlice(dim=0, key=slice(0, resnet20.N_CLASSES))],
            input_shape=tuple(scale.shape),
        )
        pipeline.add_client_preprocessing_data(json.dumps({"labels": resnet20.CIFAR10_CLASSES}).encode())
        return pipeline

    @staticmethod
    def pack_image(image):
        """An RGB (3, 32, 32) image as the slot vector the client encrypts: its 15 shifted copies (tap_copies) as the
        channels of a map in LAYOUTS[0] (zero-padded to its channels), in natural order."""
        return LAYOUTS[0].pack(tap_copies(image))

    def verify_results(self, actual, expected):
        super().verify_results(actual.real, expected)
