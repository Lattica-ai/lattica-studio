"""A CIFAR-10 network with two bootstraps at N = 2**15, trained for this pipeline with per-channel degree-4
activations. A 3 x 3 conv of 16 channels on the 32 x 32 image (the stem), then three 3 x 3 conv layers: 64 channels at
16 x 16 (stride 2), then 256 at 8 x 8 (stride 2, then 1). Layer 3 adds a second conv (with its own batch norm) of layer
1's map, with stride 2. Each conv has batch norm and an activation; average pooling and an FC give the logits.

The stem and layer 1 run on the fresh input's levels: the stem's conv and activation, then layer 1's conv (in the slot
domain, zero padding) and activation, then one SlotsToCoefs with layer 2's conv and layer 3's second read as its
tails. The fresh input holds three of EvalMod's primes (three levels) besides the StC rows, for layer 1's conv and
activation, and this SlotsToCoefs runs S1 in one level. With an odd count of primes, layer 1's conv gets whole words:
three limbs, where four primes would give it four limbs with one half used. Layers 2 and 3 each run after a
bootstrap's EvalMod, as in resnet20, and layer 3's conv runs in bootstrap 2's SlotsToCoefs; layer 3's second read is
carried across bootstrap 2 and added to its output.

All the maps are in the dense layout. Layers 2 and 3's 8 x 8 maps are in 64-value slices, one channel per slice, and
fill the real parts of the ring's slots, so both bootstraps keep only the real parts. Their convs read past a row's
end the first pixel of the next row (1 image row down at 8 x 8, 2 rows down for the stride-2 reads of layer 1's map),
and a read above or below the map is zero; the network is trained with these convs."""
import dataclasses
import itertools
import math

import torch

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.examples.advanced import resnet20
from lattica_build.examples.advanced.resnet20 import DATA, Relus
from lattica_build.operators.fhe.h_fused_bootstrap import HomFusedBootstrap
from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs
from lattica_build.operators.ml.h_conv import HomConvBase
from lattica_build.operators.ml.h_linear import HomLinear
from lattica_build.operators.ml.h_nj_conv import SUB, HomNjConv, NjLayout, bit_reverse_slices
from lattica_build.operators.polynomials.h_poly_eval_elementwise import HomPolyEvalElementwise
from lattica_build.params.bootstrapping_params import BOOT_PRECISIONS

# Per conv, its output channels and stride: the stem's, then layers 1 to 3
CONVS = ((16, 1), (64, 2), (256, 2), (256, 1))
# The map of each layer, the stem's first
LAYOUTS = (NjLayout(16, 4, dense=True), NjLayout(64, 2, dense=True), NjLayout(256, 1, dense=True),
           NjLayout(256, 1, dense=True))
# The activation positions of Relus, the stem's first
NAMES = ("stem", "L1", "L2", "L3")
# Per layer with a second read, the layer whose map it reads
READS = {3: 1}
# The activations with no bootstrap before them
LEVELED = (0, 1)


def _chebyshev(x, coefs):
    """sum_k coefs[c, k] T_k(x) on a map x [..., C, H, W]."""
    terms = [torch.ones_like(x), x]
    for _ in range(2, coefs.shape[1]):
        terms.append(2 * x * terms[-1] - terms[-2])
    return sum(coefs[:, k, None, None] * terms[k] for k in range(coefs.shape[1]))


class Net(torch.nn.Module):
    """The network in torch, with the activations the pipeline evaluates: at the stem and layer 1 their series in
    u = delta_c y, and after them their series in s / s_max, with s = D sin(2 pi u / D) / (2 pi) what EvalMod returns
    (D = 2**log_delta); each divided by delta_c."""

    def __init__(self, relus):
        super().__init__()
        channels = (3,) + tuple(out for out, _ in CONVS)
        # layer 1's conv is padded in forward
        self.convs = torch.nn.ModuleList(
            torch.nn.Conv2d(cin, cout, 3, stride, padding=0 if i == 1 else 1, bias=False)
            for i, (cin, (cout, stride)) in enumerate(zip(channels, CONVS)))
        self.norms = torch.nn.ModuleList(torch.nn.BatchNorm2d(out) for out, _ in CONVS)
        self.reads = torch.nn.ModuleDict({
            str(i): torch.nn.Sequential(torch.nn.Conv2d(CONVS[j][0], CONVS[i][0], 3, CONVS[j + 1][1] * CONVS[i][1],
                                                        padding=1, bias=False),
                                        torch.nn.BatchNorm2d(CONVS[i][0]))
            for i, j in READS.items()})
        self.fc = torch.nn.Linear(channels[-1], 10)
        self.relus = relus

    def forward(self, x):
        x = x.double()
        d = 2.0 ** self.relus.log_delta
        maps = []
        for i, (conv, norm, name) in enumerate(zip(self.convs, self.norms, NAMES)):
            delta = self.relus.deltas[name][:, None, None]
            y = norm(conv(torch.nn.functional.pad(x, (1, 1, 1, 1)) if i == 1 else x))
            if i in READS:
                y = y + self.reads[str(i)](maps[READS[i]])
            coefs = self.relus.stem if i == 0 else self.relus.blocks[name]
            if i in LEVELED:
                x = _chebyshev(delta * y, coefs) / delta
            else:
                s = d * torch.sin(2 * math.pi * delta * y / d) / (2 * math.pi)
                x = _chebyshev(s / self.relus.s_max, coefs) / delta
            maps.append(x)
        return self.fc(x.mean(dim=(-2, -1)))


def _activation(relus, name):
    """Activation name's Chebyshev coefficients [C, 5], and the delta per channel that the next layer divides the
    activation's output by. The activation is divided per channel by its x**4 coefficient, so that its T_4 coefficient
    is 1 / 8 in every channel, and the delta takes that factor."""
    coefs, delta = (relus.stem if name == "stem" else relus.blocks[name]), relus.deltas[name]
    lead = 8 * coefs[:, 4]
    coefs = coefs / lead[:, None]
    coefs[:, 4] = 1 / 8
    return coefs, delta / lead


def _tail(conv, norm, relus, name, delta_in):
    """A conv as a tail, and its weight and bias with its batch norm folded in, from delta_in times its input map to
    the units of activation name, one delta per channel."""
    weight, bias = HomConvBase._fold_batch_norm(conv.weight.detach(), None, norm.running_mean, norm.running_var,
                                                norm.weight.detach(), norm.bias.detach(), norm.eps,
                                                relus.deltas[name])
    return {"kind": "conv", "stride": conv.stride[0]}, [weight / delta_in[None, :, None, None], bias]


def _activation_op(relus, i):
    """Activation i on its layout's values in natural order, and its delta."""
    coefs, delta = _activation(relus, NAMES[i])
    layout = LAYOUTS[i]
    values = torch.stack([layout.pack_channels(coefs[:, k]) for k in range(coefs.shape[1])], dim=-1)
    return HomPolyEvalElementwise(dims=(*layout.slots_shape, coefs.shape[1])).set_data(
        values.reshape(*layout.slots_shape, coefs.shape[1])), delta


def _bootstrap(model, i, s1_levels, message_scale):
    """The bootstrap of activation i, with conv i + 1 in its SlotsToCoefs (after the last activation, no conv)."""
    relus, layout = model.relus, LAYOUTS[i]
    coefs, delta = _activation(relus, NAMES[i])
    tails, data = [], []
    if i + 1 < len(CONVS):
        tail, data = _tail(model.convs[i + 1], model.norms[i + 1], relus, NAMES[i + 1], delta)
        tails = [tail]
    return HomFusedBootstrap(tails, s1_levels, relus.s_max, relus.log_delta, layout.phases,
                             message_scale if tails else None, dense=layout.dense).set_data(coefs, *data)


def _head(model):
    """Average pooling and the FC in one HomLinear on the last activation's values (S1 order), which are delta_c times
    channel c of the map."""
    layout = LAYOUTS[-1]
    delta = _activation(model.relus, NAMES[-1])[1]
    weight = model.fc.weight.detach().double() / ((SUB * layout.phases) ** 2 * delta)
    matrix = bit_reverse_slices(torch.stack([layout.pack_channels(row) for row in weight]), layout.slice_size)
    head = HomLinear(dims=tuple(matrix.shape)).set_data(matrix, model.fc.bias.detach().double())
    # The head reduces 16,384 slots to 16. A budget of 35 rotation keys lets it do so in a few wide rotation stages,
    # which is faster than many narrow ones and takes only a few more evaluation keys.
    head.h_weight.max_rotation_keys = 35
    return head


def _stem(model):
    """The stem's conv on pack_image's copies and its activation, and the activation's delta."""
    layout = LAYOUTS[0]
    weight, bias = _tail(model.convs[0], model.norms[0], model.relus, "stem", torch.ones(3, dtype=torch.float64))[1]
    # on the image's x copies (pack_image), tap (dy, dx) of channel c is tap dy of copy 3 c + dx: a 3 x 1 kernel
    on_copies = weight.new_zeros(layout.channels, 9, 3, 1)
    for c, d in itertools.product(range(3), range(3)):
        on_copies[:, 3 * c + d, :, 0] = weight[:, c, :, d]
    conv = HomNjConv(on_copies.shape, (layout.height, layout.width), padding=(1, 0), bias=True,
                     dense=layout.dense).set_data(on_copies, bias)
    return conv, *_activation_op(model.relus, 0)


class _Graph(HomOp):
    def __init__(self, model, s1_levels):
        super().__init__()
        relus = model.relus
        # a bootstrap's input scale, q0 / 2**log_delta, where every conv before a bootstrap puts its output
        message_scale = 2 ** (BOOT_PRECISIONS["nj"].eval_mod_scale - relus.log_delta)
        layout = LAYOUTS[0]
        image_hw = (layout.height, layout.width)
        self.stem_conv, self.stem_act, delta = _stem(model)
        weight, bias = _tail(model.convs[1], model.norms[1], relus, "L1", delta)[1]
        self.conv1 = HomNjConv(weight.shape, image_hw, stride=CONVS[1][1], padding=1, bias=True,
                               dense=layout.dense).set_data(weight, bias)
        self.act1, delta = _activation_op(relus, 1)
        tail, data = _tail(model.convs[2], model.norms[2], relus, "L2", delta)
        conv, norm = model.reads["3"]
        read, read_data = _tail(conv, norm, relus, "L3", delta)
        # the stride-2 tails read layer 1's map in 64-value slices; S1 in one level (see the module docstring)
        self.slots_to_coefs = HomFusedSlotsToCoefs([tail, read], (6,), "natural", message_scale, LAYOUTS[1].phases,
                                                   dense=True).set_data(*data, *read_data)
        self.boot2, self.boot3 = (_bootstrap(model, i, s1_levels, message_scale) for i in (2, 3))
        self.head = _head(model)

    def forward(self, x: HomValue) -> HomValue:
        # the SlotsToCoefs returns layer 2's conv and layer 3's second read
        x = self.slots_to_coefs(self.act1(self.conv1(self.stem_act(self.stem_conv(x)))))
        return self.head(self.boot3(self.boot2(x[0]) + x[1]))


class Pipeline(resnet20.Pipeline):
    RELUS = Relus.from_json(DATA / "cifar10_w3wrs.json")
    # S1 of 64-value slices: six stages
    S1_LEVELS = (3, 3)
    WEIGHTS = DATA / "cifar10_w3wrs.pt"
    NET = Net

    def _load_model(self):
        model = self.NET(self.RELUS).double()
        model.load_state_dict(torch.load(self.WEIGHTS, map_location="cpu"))
        model.eval()
        return model

    def build_graph(self):
        return _Graph(self._model, self.S1_LEVELS)

    def build_params(self):
        # the fresh input's first levels drop EvalMod's 31-bit primes, so it is encrypted at their scale: each squaring
        # in an activation then keeps the scale
        return dataclasses.replace(super().build_params(), input_eval_primes=3, pt_scale=2 ** 31)

    @staticmethod
    def pack_image(image):
        """An RGB (3, 32, 32) image as the slot vector the client encrypts: nine copies as the channels of a map in
        LAYOUTS[0] (zero-padded to its channels), in natural order. Copy 3 c + d is channel c shifted by d - 1 pixels
        along x, with zeros shifted in: its pixel (y, x) is the image's (y, x + d - 1). The stem's conv then reads
        each copy along y only, which takes fewer rotations than reading the image along both axes."""
        layout = LAYOUTS[0]
        wide = torch.nn.functional.pad(image, (1, 1))
        copies = torch.stack([wide[c, :, d:d + image.shape[-1]] for c in range(3) for d in range(3)])
        return layout.pack(copies)
