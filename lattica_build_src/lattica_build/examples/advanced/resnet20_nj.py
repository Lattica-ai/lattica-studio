"""ResNet-20 at N = 2**15 with every ReLU inside a bootstrap: resnet20's graph with osmr/pytorchcv's weights (94.03% on
the CIFAR-10 test set) and per-channel deltas, on the "nj" chain. Each HomFusedBootstrap runs a ReLU after EvalMod and the convolutions after that ReLU in its SlotsToCoefs, so
the maps stay coefficient-encoded, in NjLayout, from one bootstrap to the next. The first conv and its ReLU run without
a bootstrap, on the input's levels."""
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.examples.advanced import resnet20
from lattica_build.operators.composite.module_list import ModuleListHomOp
from lattica_build.operators.fhe.h_fused_bootstrap import HomFusedBootstrap
from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs
from lattica_build.operators.ml.h_conv import HomConvBase
from lattica_build.operators.ml.h_linear import HomLinear
from lattica_build.operators.ml.h_nj_conv import SUB, HomNjConv, NjLayout, bit_reverse_slices
from lattica_build.operators.polynomials.h_poly_eval_elementwise import HomPolyEvalElementwise
from lattica_build.params.bootstrapping_params import BOOT_PRECISIONS
from lattica_build.params.params import HomParams

N = 2 ** 15
PT_SCALE = 2 ** 26
# One word of two 26-bit primes. With the "nj" profile's 4 StC primes and the 26-bit prime of its base word, a
# bootstrap has 7 levels after EvalMod: a degree-12 ReLU (4), S1 in two levels and the convolutions. The input has the
# same 7: the first conv, its ReLU (4), S1 in one level and the convolutions.
Q_LIST_PRECISION = ((52, 26),)
# 5 special primes of 61 bits: every key within the 128-bit bound at N = 2**15
N_SPECIAL_PRIMES = 5
SPECIAL_PRIME_BITS = 61
# The maps of layers 1, 2 and 3 (32 x 32, 16 x 16 and 8 x 8). Layer 1's is dense, half the values of a padded one: its
# 3 x 3 convolutions read, past a row's end, a pixel of another row in place of a zero. The graph runs on the
# transposed image with transposed kernels, which gives the same logits and puts those reads on the columns' ends.
LAYOUTS = {1: NjLayout(16, 4, dense=True), 2: NjLayout(32, 2), 3: NjLayout(64, 1)}
DATA = Path(__file__).parent / "data"
# Per ReLU position ("stem", "L{layer}B{block}r{1|2}") and per channel c: the scale delta_c = 1 / (the channel's largest
# |y| on the 45,000 CIFAR-10 training images that are not held out), which the conv before the ReLU folds in, and the
# Chebyshev coefficients (T0, T2, ..., T14) of an even degree-14 polynomial p_c(u) for |u|: a least-squares fit on that
# channel's recorded inputs u = delta_c * y, plus 1e-3 of a uniform weight over [0, 1.3], which keeps p_c bounded a
# little beyond the largest input. No labels and no training: the fit only follows the inputs the channel sees.
RELU = json.loads((DATA / "resnet20_relu_per_channel_deg14.json").read_text())
# Per ReLU position after the first ("L{layer}B{block}r{1|2}") and per channel c: the Chebyshev coefficients (degree 12,
# on t = s / s_max) of a polynomial A_c(s) ~ max(0, u), where s = D sin(2 pi u / D) / (2 pi) is what EvalMod returns for
# u = delta_c y (D = 2**log_delta, delta_c of RELU): the inverse sine and the ReLU in one polynomial.
# A_c = (o + q_c) / 2, with o an odd degree-11 least-squares fit of the inverse sine u(s) on [-s_max, s_max] and q_c an
# even degree-12 least-squares fit of |u(s)| on the channel's recorded inputs (those of RELU's fits), plus 1e-3
# of a uniform weight over [0, s_max]; s_max is the sine of 1.3. No labels and no training.
FOLDED = json.loads((DATA / "resnet20_relu_per_channel_deg12_folded.json").read_text())


@dataclass(frozen=True)
class NjRelus:
    """Every ReLU of a model, per position ("stem", "L{layer}B{block}r{1|2}"). deltas[name]: per channel c, the scale
    delta_c that the conv before the ReLU folds in, so that the ReLU reads u = delta_c y. stem: [channels, terms], per
    channel the Chebyshev series in u that the stem's ReLU evaluates. blocks[name]: [channels, terms], per channel the
    Chebyshev coefficients on t = s / s_max of A_c(s) ~ max(0, u), where s = D sin(2 pi u / D) / (2 pi) is what EvalMod
    returns (D = 2**log_delta)."""
    deltas: dict[str, torch.Tensor]
    stem: torch.Tensor
    blocks: dict[str, torch.Tensor]
    log_delta: int
    s_max: float

    @classmethod
    def from_json(cls, path):
        """The ReLUs of a JSON table whose keys are the field names."""
        table = json.loads(path.read_text())
        tensor = lambda values: torch.tensor(values, dtype=torch.float64)
        return cls({name: tensor(d) for name, d in table["deltas"].items()}, tensor(table["stem"]),
                   {name: tensor(c) for name, c in table["blocks"].items()}, table["log_delta"], table["s_max"])


def _least_squares_relus():
    """RELU's deltas, FOLDED's polynomials, and at the stem (u + |u|) / 2 with |u| RELU's fit for the channel."""
    stem = torch.zeros(LAYOUTS[1].channels, 15, dtype=torch.float64)
    stem[:, ::2] = torch.tensor(RELU["stem"]["coefs"], dtype=torch.float64) / 2
    stem[:, 1] += 0.5
    deltas = {name: torch.tensor(relu["delta"], dtype=torch.float64) for name, relu in RELU.items()}
    blocks = {name: torch.tensor(FOLDED[name], dtype=torch.float64) for name in RELU if name != "stem"}
    return NjRelus(deltas, stem, blocks, FOLDED["log_delta"], FOLDED["s_max"])


def _conv(conv, bn, delta_out, delta_in):
    """A conv as a tail, and its weight and bias with its batch norm folded in, from delta_in times its input map to
    delta_out times its output, one delta per channel: the units the ReLUs work in."""
    weight, mean, var, gamma, beta = (t.detach().double() for t in (conv.weight.transpose(-1, -2), bn.running_mean,
                                                                     bn.running_var, bn.weight, bn.bias))
    weight, bias = HomConvBase._fold_batch_norm(weight, None, mean, var, gamma, beta, bn.eps, delta_out)
    tail = {"kind": "conv", "out_channels": conv.out_channels, "kernel": conv.kernel_size[0], "stride": conv.stride[0]}
    return tail, [weight / delta_in[None, :, None, None], bias]


def _block_input_tails(relus, layer, block, model_block, delta_in):
    """The tails, with their data, of the ReLU before a block, whose delta is delta_in: the block's first conv, into
    the units of the block's first ReLU, and its shortcut, a conv where it downsamples, else the identity, into those
    of its second ReLU."""
    delta1, delta2 = (relus.deltas[f"L{layer}B{block}r{r}"] for r in (1, 2))
    tail, data = _conv(model_block.conv1, model_block.bn1, delta1, delta_in)
    if model_block.downsample is None:
        return [tail, {"kind": "scale"}], data + [delta2 / delta_in]
    shortcut, shortcut_data = _conv(*model_block.downsample, delta2, delta_in)
    return [tail, shortcut], data + shortcut_data


def _relu_bootstrap(relus, s1_levels, message_scale, layer, name, tails, data):
    """The bootstrap of the ReLU at position `name` of a layer-`layer` map, its folded polynomial per channel, with
    these tails, which put their output at message_scale."""
    layout = LAYOUTS[layer]
    # layer 2's convolutions read layer 1's last map in the padded layout
    padded_tails = layout.dense and any(tail.get("stride") == 2 for tail in tails)
    return HomFusedBootstrap(layout.channels, layout.phases, tails, s1_levels, relus.s_max, relus.log_delta,
                             message_scale if tails else None, layout.dense,
                             padded_tails).set_data(relus.blocks[name], *data)


class _NjStem(HomOp):
    """The first conv and its ReLU without a bootstrap: on the image's values, the conv with the first delta folded in,
    the ReLU per value, relus.stem's series for the channel, then the first block's tails."""

    def __init__(self, model, first_block, relus, message_scale):
        super().__init__()
        layout = LAYOUTS[1]
        delta = relus.deltas["stem"]
        self.conv = HomNjConv(3, layout.channels, 3, layout.phases, layout.dense).set_data(
            *_conv(model.conv1, model.bn1, delta, torch.ones(3, dtype=torch.float64))[1])
        terms = relus.stem.shape[1]
        values = torch.stack([layout.pack_channels(relus.stem[:, k]) for k in range(terms)], dim=-1)
        values = values.reshape(*layout.slots_shape, terms)
        self.relu = HomPolyEvalElementwise(dims=values.shape).set_data(values)
        tails, data = _block_input_tails(relus, 1, 1, first_block, delta)
        self.slots_to_coefs = HomFusedSlotsToCoefs(layout.channels, layout.phases, tails, (7,), "natural",
                                                   message_scale, layout.dense).set_data(*data)

    def forward(self, x: HomValue) -> HomValue:
        return self.slots_to_coefs(self.relu(self.conv(x)))


class _NjBlock(HomOp):
    """A residual block, on its first conv's output and its shortcut stacked: the first ReLU's bootstrap runs the
    second conv, the shortcut is added, and the second ReLU's bootstrap runs the next block's tails (after the last
    block, none: it returns the ReLU's values)."""

    def __init__(self, layer, block, model_block, next_tails, relus, s1_levels, message_scale):
        super().__init__()
        delta1, delta2 = (relus.deltas[f"L{layer}B{block}r{r}"] for r in (1, 2))
        conv2, data = _conv(model_block.conv2, model_block.bn2, delta2, delta1)
        self.relu1 = _relu_bootstrap(relus, s1_levels, message_scale, layer, f"L{layer}B{block}r1", [conv2], data)
        self.relu2 = _relu_bootstrap(relus, s1_levels, message_scale, layer, f"L{layer}B{block}r2", *next_tails)

    def forward(self, x: HomValue) -> HomValue:
        return self.relu2(self.relu1(x[0]) + x[1])


def _head(model, relus):
    """Average pooling and the FC in one HomLinear on the last ReLU's values (S1 order), which are delta_c times
    channel c of the map: logit k sums fc.weight[k, c] / (64 delta_c) times them, plus the FC's bias."""
    layout = LAYOUTS[3]
    weight = model.fc.weight.detach().double() / ((SUB * layout.phases) ** 2 * relus.deltas["L3B3r2"])
    matrix = bit_reverse_slices(torch.stack([layout.pack_channels(row) for row in weight]))
    return HomLinear(dims=tuple(matrix.shape)).set_data(matrix, model.fc.bias.detach().double())


class _NjResnetGraph(HomOp):
    """The model with these ReLUs, its bootstraps' S1 in s1_levels, on the chain of the boot_precision profile."""

    def __init__(self, model, relus, s1_levels, boot_precision):
        super().__init__()
        # A bootstrap's input scale, q0 / 2**log_delta, where every bootstrap puts its convolutions' output
        message_scale = 2 ** (BOOT_PRECISIONS[boot_precision].eval_mod_scale - relus.log_delta)
        stages = (model.layer1, model.layer2, model.layer3)
        blocks = [(layer, block, model_block) for layer, stage in enumerate(stages, 1)
                  for block, model_block in enumerate(stage, 1)]
        self.stem = _NjStem(model, blocks[0][2], relus, message_scale)
        self.blocks = ModuleListHomOp(
            _NjBlock(layer, block, model_block,
                     _block_input_tails(relus, *after, relus.deltas[f"L{layer}B{block}r2"]) if after else ([], []),
                     relus, s1_levels, message_scale)
            for (layer, block, model_block), after in zip(blocks, blocks[1:] + [None]))
        self.head = _head(model, relus)

    def forward(self, x: HomValue) -> HomValue:
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


class Pipeline(resnet20.Pipeline):
    RELUS = _least_squares_relus()
    S1_LEVELS = (4, 3)
    BOOT_PRECISION = "nj"
    # chenyaofo's cifar10_resnet20 architecture with osmr/pytorchcv's resnet20_cifar10 weights (MIT), keys renamed
    WEIGHTS = DATA / "resnet20_cifar10_pytorchcv.pt"

    def _load_model(self):
        model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20", pretrained=False, verbose=False)
        model.load_state_dict(torch.load(self.WEIGHTS, map_location="cpu"))
        model.eval()
        return model

    def build_graph(self):
        return _NjResnetGraph(self._model, self.RELUS, self.S1_LEVELS, self.BOOT_PRECISION)

    def build_params(self):
        return HomParams(full_q_list_precision=Q_LIST_PRECISION, n=N, pt_scale=PT_SCALE, sk_hw=1024,
                         num_special_primes=N_SPECIAL_PRIMES, special_prime_bits=SPECIAL_PRIME_BITS, real_boot=False,
                         n_slots=N // 2, boot_precision=self.BOOT_PRECISION, input_holds_stc_rows=True)

    @staticmethod
    def pack_image(image):
        """An RGB (3, 32, 32) image as the slot vector the client encrypts: its transpose's values in LAYOUTS[1]
        (channels zero-padded), in natural order."""
        layout = LAYOUTS[1]
        padded = torch.nn.functional.pad(image.transpose(-1, -2), (0, 0, 0, 0, 0, layout.channels - image.shape[0]))
        return layout.pack(padded)
