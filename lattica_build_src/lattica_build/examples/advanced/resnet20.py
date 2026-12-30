"""ResNet-20 on CIFAR-10 at N = 2**15 with every ReLU inside a low-precision bootstrap, with osmr/pytorchcv's
weights and per-channel deltas. Each HomFusedBootstrap runs a ReLU after EvalMod and the convolutions after that ReLU
in its SlotsToCoefs, so the maps stay coefficient-encoded, in NjLayout, from one bootstrap to the next. The first conv
and its ReLU run without a bootstrap, on the input's levels. The client sends the image as three shifted copies per
color channel (see x_copies), so the first conv reads along one axis only, which takes fewer rotations."""
import io
import itertools
import json
import pickle
import random
import zipfile
from dataclasses import dataclass
from pathlib import Path

import torch

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.base_classes.pipeline_wrapper import PipelineWrapper
from lattica_build.examples.downloads import fetch
from lattica_build.operators.arithmetic.h_const_add import HomConstAdd
from lattica_build.operators.arithmetic.h_const_mul import HomConstMul
from lattica_build.operators.client_ops import Softmax
from lattica_build.operators.composite.module_list import ModuleListHomOp
from lattica_build.operators.fhe.h_fused_bootstrap import HomFusedBootstrap
from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs
from lattica_build.operators.ml.h_conv import HomConvBase
from lattica_build.operators.ml.h_linear import HomLinear
from lattica_build.operators.ml.h_nj_conv import SUB, HomNjConv, NjLayout, bit_reverse_slices
from lattica_build.operators.polynomials.h_poly_eval_elementwise import HomPolyEvalElementwise
from lattica_build.operators.shape.h_slice import HomSlice
from lattica_build.params.bootstrapping_params import LOW_PRECISION
from lattica_build.params.params import HomParams, SecurityPreset

PRESET = SecurityPreset.N15_HW1024
N = 2 ** PRESET.log_n
PT_SCALE = 2 ** 26
# One word of two 26-bit primes. A bootstrap has 7 levels after EvalMod: a degree-12 ReLU (4), S1 in two levels and
# the convolutions. They come from the chain's StC primes, this word and the 26-bit prime of LOW_PRECISION's base
# word, so the chain gets 4 StC primes. The input has the same 7 levels: the first conv, its ReLU (4), S1 in one level
# and the convolutions.
Q_LIST_PRECISION = ((52, 26),)
# The maps of layers 1 and 3 (32 x 32 and 8 x 8), where the first conv and the head pack their values. Layer 1's is
# dense, half the values of a padded one: its 3 x 3 convolutions read, past a row's end, a pixel of another row in
# place of a zero. The graph runs on the transposed image with transposed kernels, which gives the same logits and
# puts those reads on the columns' ends.
LAYOUTS = {1: NjLayout(16, 4, dense=True), 3: NjLayout(64, 1)}
DATA = Path(__file__).parent / "data"
# The ReLUs, per position ("stem", "L{layer}B{block}r{1|2}") and per channel c. No labels and no training: every fit
# follows only the inputs the channel sees on the 45,000 CIFAR-10 training images that are not held out.
# - "delta": per position, the scale delta_c = 1 / (the channel's largest |y| on those images), which the conv before
#   the ReLU folds in, so the ReLU's input is u = delta_c y.
# - "stem": the first ReLU, which runs without a bootstrap: the Chebyshev coefficients (T0, T2, ..., T14) of an even
#   degree-14 polynomial for |u|, a least-squares fit on the channel's recorded inputs plus 1e-3 of a uniform weight
#   over [0, 1.3], which keeps it bounded a little beyond the largest input.
# - "L{layer}B{block}r{1|2}": the Chebyshev coefficients (degree 12, on t = s / s_max) of a polynomial A_c(s) ~
#   max(0, u), where s = D sin(2 pi u / D) / (2 pi) is what EvalMod returns for u (D = 2**log_delta): the inverse sine
#   and the ReLU in one polynomial. A_c = (o + q_c) / 2, with o an odd degree-11 least-squares fit of the inverse sine
#   u(s) on [-s_max, s_max] and q_c an even degree-12 least-squares fit of |u(s)| on the channel's recorded inputs,
#   plus 1e-3 of a uniform weight over [0, s_max]; s_max is the sine of 1.3.
RELU = json.loads((DATA / "resnet20_relu_per_channel_deg12_folded.json").read_text())
# osmr/pytorchcv's resnet20_cifar10 weights (MIT), 94.03% on the CIFAR-10 test set, and the archive's SHA-256. The
# ReLU fits above are for these weights.
WEIGHTS_URL = "https://github.com/osmr/imgclsmob/releases/download/v0.0.163/resnet20_cifar10-0597-9b0024ac.pth.zip"
WEIGHTS_SHA256 = "b6c623f0bc4c0dec4bb7cbf97e051616c8227d792f947d000f57722dafc09810"

# The official CIFAR-10 test batch, and the normalization the model was trained with.
CIFAR_BATCH = Path(__file__).parent / "data" / "cifar10_test_batch"
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
# CIFAR-10 labels in the model's output-index order; the query client gets them as metadata.
CIFAR10_CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck')
N_CLASSES = len(CIFAR10_CLASSES)
N_TEST_IMAGES = 10_000
PROBABILITY_TOLERANCE = 0.01   # max error of a decrypted class probability against the clear run


@dataclass(frozen=True)
class Relus:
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
    """RELU's deltas and block polynomials, and at the stem (u + |u|) / 2 with |u| RELU's fit for the channel."""
    stem = torch.zeros(LAYOUTS[1].channels, 15, dtype=torch.float64)
    stem[:, ::2] = torch.tensor(RELU["stem"], dtype=torch.float64) / 2
    stem[:, 1] += 0.5
    deltas = {name: torch.tensor(delta, dtype=torch.float64) for name, delta in RELU["delta"].items()}
    blocks = {name: torch.tensor(RELU[name], dtype=torch.float64) for name in deltas if name != "stem"}
    return Relus(deltas, stem, blocks, RELU["log_delta"], RELU["s_max"])


def x_copies(image):
    """An RGB (3, H, W) image as nine copies [9, H, W]: copy 3 c + d is channel c shifted by d - 1 pixels along x,
    with zeros shifted in, so its pixel (y, x) is the image's (y, x + d - 1). A 3 x 3 conv of the image is then a
    3 x 1 conv of the copies (see on_copies), which reads along y only."""
    wide = torch.nn.functional.pad(image, (1, 1))
    return torch.stack([wide[c, :, d:d + image.shape[-1]] for c in range(3) for d in range(3)])


def on_copies(weight):
    """A 3 x 3 conv's weight [out, 3, 3, 3] as the 3 x 1 kernel [out, 9, 3, 1] on x_copies: tap (dy, dx) of channel c
    is tap dy of copy 3 c + dx."""
    kernel = weight.new_zeros(weight.shape[0], 9, 3, 1)
    for c, d in itertools.product(range(3), range(3)):
        kernel[:, 3 * c + d, :, 0] = weight[:, c, :, d]
    return kernel


def _conv(conv, bn, delta_out, delta_in):
    """A conv as a tail, and its weight and bias with its batch norm folded in, from delta_in times its input map to
    delta_out times its output, one delta per channel: the units the ReLUs work in."""
    weight, mean, var, gamma, beta = (t.detach().double() for t in (conv.weight.transpose(-1, -2), bn.running_mean,
                                                                     bn.running_var, bn.weight, bn.bias))
    weight, bias = HomConvBase._fold_batch_norm(weight, None, mean, var, gamma, beta, bn.eps, delta_out)
    tail = {"kind": "conv", "stride": conv.stride[0]}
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


class _Stem(HomOp):
    """The first conv and its ReLU without a bootstrap: on the image's values, the conv with the first delta folded in,
    the ReLU per value, relus.stem's series for the channel, then the first block's tails, which put their output at
    message_scale."""

    def __init__(self, model, first_block, relus, message_scale):
        super().__init__()
        layout = LAYOUTS[1]
        delta = relus.deltas["stem"]
        weight, bias = _conv(model.conv1, model.bn1, delta, torch.ones(3, dtype=torch.float64))[1]
        kernel = on_copies(weight)
        self.conv = HomNjConv(kernel.shape, (layout.height, layout.width), padding=(1, 0), bias=True,
                              dense=layout.dense).set_data(kernel, bias)
        terms = relus.stem.shape[1]
        values = torch.stack([layout.pack_channels(relus.stem[:, k]) for k in range(terms)], dim=-1)
        values = values.reshape(*layout.slots_shape, terms)
        self.relu = HomPolyEvalElementwise(dims=values.shape).set_data(values)
        tails, data = _block_input_tails(relus, 1, 1, first_block, delta)
        self.slots_to_coefs = HomFusedSlotsToCoefs(tails, (7,), "natural", message_scale,
                                                   layout.phases, dense=layout.dense).set_data(*data)

    def forward(self, x: HomValue) -> HomValue:
        return self.slots_to_coefs(self.relu(self.conv(x)))


class _Block(HomOp):
    """A residual block, on its first conv's output and its shortcut stacked: the first ReLU's bootstrap runs the
    second conv, the shortcut is added, and the second ReLU's bootstrap runs the next block's tails (after the last
    block, none: it returns the ReLU's values). Each bootstrap evaluates its ReLU's folded polynomial per channel,
    with its S1 in s1_levels, and its tails put their output at message_scale."""

    def __init__(self, layer, block, model_block, next_tails, relus, s1_levels, message_scale):
        super().__init__()
        name1, name2 = (f"L{layer}B{block}r{r}" for r in (1, 2))
        dense = layer == 1 and LAYOUTS[1].dense
        conv2, data = _conv(model_block.conv2, model_block.bn2, relus.deltas[name2], relus.deltas[name1])
        # the block's maps: 32 x 32 in layer 1, then half the side per layer
        phases = LAYOUTS[1].phases >> (layer - 1)
        self.relu1 = HomFusedBootstrap([conv2], s1_levels, relus.s_max, relus.log_delta, phases, message_scale,
                                       dense=dense, short_cosine=True).set_data(relus.blocks[name1], *data)
        tails, data = next_tails
        # layer 2's convolutions read layer 1's last map in the padded layout
        padded_tails = dense and any(tail.get("stride") == 2 for tail in tails)
        self.relu2 = HomFusedBootstrap(tails, s1_levels, relus.s_max, relus.log_delta, phases,
                                       message_scale if tails else None, dense=dense,
                                       padded_tails=padded_tails, short_cosine=True).set_data(
            relus.blocks[name2], *data)

    def forward(self, x: HomValue) -> HomValue:
        return self.relu2(self.relu1(x[0]) + x[1])


def _head(model, relus):
    """Average pooling and the FC in one HomLinear on the last ReLU's values (S1 order), which are delta_c times
    channel c of the map: logit k sums fc.weight[k, c] / (64 delta_c) times them, plus the FC's bias."""
    layout = LAYOUTS[3]
    weight = model.fc.weight.detach().double() / ((SUB * layout.phases) ** 2 * relus.deltas["L3B3r2"])
    matrix = bit_reverse_slices(torch.stack([layout.pack_channels(row) for row in weight]))
    return HomLinear(dims=tuple(matrix.shape)).set_data(matrix, model.fc.bias.detach().double())


class _ResnetGraph(HomOp):
    """The model with these ReLUs, its bootstraps' S1 in s1_levels."""

    def __init__(self, model, relus, s1_levels):
        super().__init__()
        # A bootstrap's input scale, q0 / 2**log_delta, where every bootstrap puts its convolutions' output
        message_scale = 2 ** (LOW_PRECISION.eval_mod_scale - relus.log_delta)
        stages = (model.layer1, model.layer2, model.layer3)
        blocks = [(layer, block, model_block) for layer, stage in enumerate(stages, 1)
                  for block, model_block in enumerate(stage, 1)]
        self.stem = _Stem(model, blocks[0][2], relus, message_scale)
        self.blocks = ModuleListHomOp(
            _Block(layer, block, model_block,
                   _block_input_tails(relus, *after, relus.deltas[f"L{layer}B{block}r2"]) if after else ([], []),
                   relus, s1_levels, message_scale)
            for (layer, block, model_block), after in zip(blocks, blocks[1:] + [None]))
        self.head = _head(model, relus)

    def forward(self, x: HomValue) -> HomValue:
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def _normalization(pack_image) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-slot scale and shift that turn the client's pixels in [0, 1], packed by pack_image, into (x - mean) / std;
    zero off the image's slots."""
    mean, std = torch.tensor(CIFAR10_MEAN, dtype=torch.float64), torch.tensor(CIFAR10_STD, dtype=torch.float64)
    ones = torch.ones(3, 32, 32, dtype=torch.float64)
    return pack_image(ones / std[:, None, None]), pack_image(ones * (-mean / std)[:, None, None])


def _download_weights() -> dict[str, torch.Tensor]:
    """The state dict of WEIGHTS_URL, downloaded once (fetch)."""
    with zipfile.ZipFile(fetch(WEIGHTS_URL, WEIGHTS_SHA256)) as zipped:
        (name,) = zipped.namelist()
        return torch.load(io.BytesIO(zipped.read(name)), map_location="cpu", weights_only=True)


class Pipeline(PipelineWrapper):
    RELUS = _least_squares_relus()
    S1_LEVELS = (4, 3)

    def _load_model(self):
        # chenyaofo's cifar10_resnet20 architecture takes pytorchcv's entries by position: they come in the same
        # order under other names
        model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20", pretrained=False, verbose=False)
        model.load_state_dict(dict(zip(model.state_dict(), _download_weights().values(), strict=True)))
        model.eval()
        return model

    def build_graph(self):
        """The homomorphic part of the pipeline: the network self._model on the packed, normalized image."""
        return _ResnetGraph(self._model, self.RELUS, self.S1_LEVELS)

    def build_pipeline(self):
        self._model = self._load_model()
        scale, shift = _normalization(self.pack_image)
        pipeline = HomomorphicPipeline(
            # The client normalizes the pixels it packed, and turns the logits into probabilities.
            client_pre=[
                HomConstMul(dims=scale.shape).set_data(scale),
                HomConstAdd(dims=shift.shape).set_data(shift),
            ],
            hom=self.build_graph(),
            client_post=[
                HomSlice(dim=0, key=slice(0, N_CLASSES)),
                Softmax(dim=-1),
            ],
            input_shape=tuple(scale.shape),
        )
        pipeline.add_client_preprocessing_data(json.dumps({"labels": CIFAR10_CLASSES}).encode())
        return pipeline

    def build_params(self):
        return HomParams(full_q_list_precision=Q_LIST_PRECISION, preset=PRESET, pt_scale=PT_SCALE, n_slots=N // 2,
                         low_precision_boot=True, input_holds_stc_rows=True)

    @staticmethod
    def load_cifar_sample(index=None):
        """A test image as the client sends it, pixels in [0, 1] as float64 (3, 32, 32), and its class.
        index None picks a random image."""
        with CIFAR_BATCH.open("rb") as batch_file:
            batch = pickle.load(batch_file, encoding="bytes")
        if index is None:
            index = random.randrange(len(batch[b"labels"]))
        image = torch.tensor(batch[b"data"][index], dtype=torch.float64).reshape(3, 32, 32) / 255
        return image, CIFAR10_CLASSES[int(batch[b"labels"][index])]

    @staticmethod
    def normalize(image):
        """Pixels in [0, 1] as the torch model reads them: (x - mean) / std."""
        mean = torch.tensor(CIFAR10_MEAN, dtype=torch.float64)[:, None, None]
        std = torch.tensor(CIFAR10_STD, dtype=torch.float64)[:, None, None]
        return (image - mean) / std

    @staticmethod
    def pack_image(image):
        """An RGB (3, 32, 32) image as the slot vector the client encrypts: the x_copies of its transpose as the
        channels of a map in LAYOUTS[1] (zero-padded to its channels), in natural order."""
        return LAYOUTS[1].pack(x_copies(image.transpose(-1, -2)))

    def _set_example_pt(self):
        self._index = random.randrange(N_TEST_IMAGES)
        self._img, self._category = self.load_cifar_sample(self._index)
        return self.pack_image(self._img)

    def verify_results(self, actual, expected):
        # Both hold the class probabilities the client's post block computes. The torch model's class is
        # only printed, because the polynomial ReLU changes the class of about 1.5% of the test images.
        with torch.no_grad():
            model_logits = self._model(self.normalize(self._img).to(torch.float32).unsqueeze(0))[0]
        decrypted, clear, model = (CIFAR10_CLASSES[int(scores.argmax())] for scores in (actual, expected, model_logits))
        print(f"[resnet20] image #{self._index} category: {self._category}   |   predicted (decrypted): {decrypted}   |   "
              f"(clear run): {clear}   |   (torch model): {model}")
        torch.testing.assert_close(actual, expected, rtol=0, atol=PROBABILITY_TOLERANCE)
