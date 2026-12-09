import json
import pickle
import random
from pathlib import Path
import numpy as np
import torch

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.base_classes.pipeline_wrapper import PipelineWrapper
from lattica_build.operators.arithmetic.h_const_add import HomConstAdd
from lattica_build.operators.arithmetic.h_const_mul import HomConstMul
from lattica_build.operators.client_ops import Softmax
from lattica_build.operators.fhe.h_bootstrap import Bootstrap
from lattica_build.operators.ml.h_mux_conv import HomMuxConv, HomMuxConvBnFused, MuxLayout
from lattica_build.operators.polynomials.h_poly_eval import HomPolyEval
from lattica_build.operators.shape.h_slice import HomSlice
from lattica_build.operators.slots.h_real_imag import HomSplitRealImag
from lattica_build.operators.slots.h_sum_slots import HomSumSlots
from lattica_build.params.params import HomParams

N = 2 ** 16
SUBRING_SLOTS = 2 ** 14                      # stem tile = 32*32*16 = 16384 < N/2
PT_SCALE = 2 ** 30
Q_LIST_PRECISION = ((60, 30),) * 3 + ((30,),)   # 7 levels after each bootstrap
N_SPECIAL_PRIMES = 9
RELU_DEG = 63                                # 6 levels on the tree; relu(6) + conv(1) = 7 exactly
STEM_CHANNELS = 16                           # RGB (3) zero-padded up to 16 channels

# Per-stage map (C, H, W) after the stage's downsampling.
STEM_LAYOUT = (16, 32, 32)
LAYER_IN = {1: (16, 32, 32), 2: (16, 32, 32), 3: (32, 16, 16)}

LAYER_OUT = {1: (16, 32, 32), 2: (32, 16, 16), 3: (64, 8, 8)}


# ReLU-domain scaling folded into each conv's BN affine (per block, per conv).
DELTA_INITIAL = 0.1806
DELTAS = [
    [[0.1722, 0.1310], [0.1973, 0.1273], [0.2429, 0.1275]],   # layer 1
    [[0.1906, 0.1232], [0.3359, 0.1161], [0.2869, 0.0893]],   # layer 2
    [[0.2563, 0.1762], [0.2739, 0.1279], [0.2108, 0.0348]],   # layer 3
]

# The official CIFAR-10 test batch, and the normalization the model was trained with.
CIFAR_BATCH = Path(__file__).parent / "data" / "cifar10_test_batch"
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
# CIFAR-10 labels in the model's output-index order; the query client gets them as metadata.
CIFAR10_CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck')
N_CLASSES = len(CIFAR10_CLASSES)


def stem_layout() -> MuxLayout:
    """The slot of every channel of every pixel of the image the client packs."""
    return MuxLayout(*STEM_LAYOUT, SUBRING_SLOTS)


def _normalization() -> tuple[torch.Tensor, torch.Tensor]:
    """Per-slot scale and shift that turn the client's raw 0-255 pixels into (x / 255 - mean) / std."""
    mean, std = torch.tensor(CIFAR10_MEAN, dtype=torch.float64), torch.tensor(CIFAR10_STD, dtype=torch.float64)
    scale = torch.zeros(STEM_CHANNELS, dtype=torch.float64)   # zero on the padded channels
    shift = torch.zeros(STEM_CHANNELS, dtype=torch.float64)
    scale[:3], shift[:3] = 1 / (255 * std), -mean / std
    return stem_layout().pack_channels(scale), stem_layout().pack_channels(shift)


class _ReLU(HomOp):
    """max(0, x / delta) = x / (2 delta) + |x| / (2 delta). |x| is even, so the poly eval
    takes it through z = T2 at half the degree; the linear term is one scalar multiply."""

    def __init__(self, delta: float):
        super().__init__()
        self.slope = 1 / (2 * delta)
        self.abs = HomPolyEval(func=lambda x: np.abs(x) / (2 * delta), degree=RELU_DEG)

    def forward(self, x: HomValue) -> HomValue:
        return self.abs(x) + self.slope * x   # the add writes into its first operand: the polynomial's output, at the lower level


def make_relu(delta: float) -> HomOp:
    return _ReLU(delta)


def _conv_bn(conv, bn, layout, delta, *, weight=None):
    """A mux convolution with its batch norm and the next ReLU's 1/delta folded in."""
    _, height, width = layout
    weight = conv.weight if weight is None else weight
    return HomMuxConvBnFused(
        kernel_shape=tuple(weight.shape), image_hw=(height, width),
        stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
    ).set_data(weight, None, bn.running_mean, bn.running_var, bn.weight, bn.bias, bn.eps, delta)


def _transition_conv_bn(conv, bn, skip_conv, skip_bn, layout, delta, skip_delta):
    """A transition block's strided conv and its shortcut conv as one mux conv, each with its batch norm and the
    next ReLU's 1/delta folded in. Both read the same input at the same stride, and the shortcut's taps are among
    the main conv's. So the shortcut's weight goes in the imaginary part of those taps, and its output comes out
    in the imaginary part. HomSplitRealImag returns twice each part, so the weight and the bias are halved."""
    assert skip_conv.stride == conv.stride and tuple(skip_conv.dilation) == tuple(conv.dilation) == (1, 1)
    # The shortcut's tap (0, 0) reads the input pixel of the main conv's tap `first`: 1x1 in a padded 3x3, its center.
    first = [pad - skip_pad for pad, skip_pad in zip(conv.padding, skip_conv.padding)]
    last = [f + size for f, size in zip(first, skip_conv.kernel_size)]
    assert min(first) >= 0 and all(l <= size for l, size in zip(last, conv.kernel_size))
    _, height, width = layout
    weight, bias = (t.detach().to(torch.complex128) for t in HomMuxConv._fold_batch_norm(
        conv.weight, None, bn.running_mean, bn.running_var, bn.weight, bn.bias, bn.eps, delta))
    skip_weight, skip_bias = (t.detach() for t in HomMuxConv._fold_batch_norm(
        skip_conv.weight, None, skip_bn.running_mean, skip_bn.running_var, skip_bn.weight, skip_bn.bias,
        skip_bn.eps, skip_delta))
    weight[:, :, first[0]:last[0], first[1]:last[1]] += 1j * skip_weight
    return HomMuxConv(
        kernel_shape=tuple(weight.shape), image_hw=(height, width),
        stride=conv.stride, padding=conv.padding, dilation=conv.dilation, bias=True,
    ).set_data(weight / 2, (bias + 1j * skip_bias) / 2)


# A bootstrap sits right before each ReLU: the ReLU takes 6 of its 7 levels and the
# next conv the last one, so every conv runs on the bottom of the chain.
class _MuxStem(HomOp):
    def __init__(self, model):
        super().__init__()
        weight = torch.zeros(STEM_LAYOUT[0], STEM_CHANNELS, 3, 3, dtype=torch.float64)
        weight[:, :3] = model.conv1.weight
        self.convBN = _conv_bn(model.conv1, model.bn1, STEM_LAYOUT,
                              DELTA_INITIAL, weight=weight)
        self.bootstrap = Bootstrap()
        self.relu = make_relu(DELTA_INITIAL)

    def forward(self, x: HomValue) -> HomValue:
        x = self.convBN(x)
        x = self.bootstrap(x)
        return self.relu(x)


class _MuxBlock(HomOp):
    def __init__(self, model, layer, block):
        super().__init__()
        input_layout = LAYER_IN[layer] if block == 1 else LAYER_OUT[layer]
        output_layout = LAYER_OUT[layer]
        first_relu_scale, second_relu_scale = DELTAS[layer - 1][block - 1]
        self.is_transition = model.downsample is not None
        if self.is_transition:
            # one conv gives the residual in its real part and the shortcut in its imaginary part
            self.convBN1 = _transition_conv_bn(model.conv1, model.bn1, *model.downsample, input_layout,
                                               first_relu_scale, second_relu_scale)
            self.split = HomSplitRealImag()
            self.residual_part, self.shortcut_part = HomSlice(dim=0, key=0), HomSlice(dim=0, key=1)
        else:
            self.convBN1 = _conv_bn(model.conv1, model.bn1, input_layout, first_relu_scale)
            self.skip_delta = second_relu_scale
        self.bootstrap1 = Bootstrap()
        self.relu1 = make_relu(first_relu_scale)
        self.convBN2 = _conv_bn(model.conv2, model.bn2, output_layout, second_relu_scale)
        self.bootstrap2 = Bootstrap()
        self.relu2 = make_relu(second_relu_scale)

    def forward(self, x: HomValue) -> HomValue:
        if self.is_transition:
            parts = self.split(self.convBN1(x))
            residual, shortcut = self.residual_part(parts), self.shortcut_part(parts)
        else:
            residual, shortcut = self.convBN1(x), self.skip_delta * x

        residual = self.bootstrap1(residual)
        residual = self.relu1(residual)
        residual = self.convBN2(residual)
        x = residual + shortcut
        x = self.bootstrap2(x)
        return self.relu2(x)


class _MuxLayer(HomOp):
    def __init__(self, model, layer):
        super().__init__()
        self.block1 = _MuxBlock(model[0], layer, 1)
        self.block2 = _MuxBlock(model[1], layer, 2)
        self.block3 = _MuxBlock(model[2], layer, 3)

    def forward(self, x: HomValue) -> HomValue:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return x


class _MuxHead(HomOp):
    def __init__(self, model):
        super().__init__()
        channels, height, width = LAYER_OUT[3]
        spatial_positions = height * width
        # the last ReLU leaves one level, for the FC
        # one sum per channel, over its spatial positions
        self.avgpool = HomSumSlots(nb_cols=channels)
        # SumSlots supplies a sum; fold the averaging factor into the FC weights.
        fc_weights = model.fc.weight.reshape(10, channels, 1, 1)
        self.fc = HomMuxConv(kernel_shape=(10, channels, 1, 1), image_hw=(1, 1), padding=(0, 0), bias=True).set_data(
            weight=fc_weights / spatial_positions, bias=model.fc.bias)

    def forward(self, x: HomValue) -> HomValue:
        x = self.avgpool(x)
        return self.fc(x)


class _MuxResnetGraph(HomOp):
    def __init__(self, model):
        super().__init__()
        self.stem = _MuxStem(model)
        self.layer1 = _MuxLayer(model.layer1, 1)
        self.layer2 = _MuxLayer(model.layer2, 2)
        self.layer3 = _MuxLayer(model.layer3, 3)
        self.head = _MuxHead(model)

    def forward(self, x: HomValue) -> HomValue:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.head(x)


class Pipeline(PipelineWrapper):
    def _load_model(self):
        model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20",
                               pretrained=True, verbose=False)
        model.eval()
        return model

    def build_pipeline(self):
        self._model = self._load_model()
        scale, shift = _normalization()
        pipeline = HomomorphicPipeline(
            # The client normalizes the raw pixels it packed, and turns the logits into probabilities.
            client_pre=[
                HomConstMul(dims=(SUBRING_SLOTS,)).set_data(scale),
                HomConstAdd(dims=(SUBRING_SLOTS,)).set_data(shift),
            ],
            hom=_MuxResnetGraph(self._model),
            # the FC's 1x1 output layout puts logit c at slot c
            client_post=[
                HomSlice(dim=0, key=slice(0, N_CLASSES)),
                Softmax(dim=-1),
            ],
            input_shape=(SUBRING_SLOTS,),
        )
        pipeline.add_client_preprocessing_data(json.dumps({"labels": CIFAR10_CLASSES}).encode())
        return pipeline

    def build_params(self):
        return HomParams(
            full_q_list_precision=Q_LIST_PRECISION,
            n=N,
            pt_scale=PT_SCALE,
            sk_hw=1024,
            num_special_primes=N_SPECIAL_PRIMES,
            n_slots=SUBRING_SLOTS,
        )

    @staticmethod
    def load_cifar_sample(index=None):
        """A test image as the client sends it, raw 0-255 pixels as float64 (3, 32, 32), and its class.
        index None picks a random image."""
        with CIFAR_BATCH.open("rb") as batch_file:
            batch = pickle.load(batch_file, encoding="bytes")
        if index is None:
            index = random.randrange(len(batch[b"labels"]))
        image = torch.tensor(batch[b"data"][index], dtype=torch.float64).reshape(3, 32, 32)
        return image, CIFAR10_CLASSES[int(batch[b"labels"][index])]

    @staticmethod
    def normalize(image):
        """Raw 0-255 pixels as the torch model reads them: (x / 255 - mean) / std."""
        mean = torch.tensor(CIFAR10_MEAN, dtype=torch.float64)[:, None, None]
        std = torch.tensor(CIFAR10_STD, dtype=torch.float64)[:, None, None]
        return (image / 255 - mean) / std

    @staticmethod
    def pack_image(image):
        """An RGB (3, 32, 32) image as the slot vector the client encrypts."""
        # RGB zero-padded to the stem's channels, so the stem has the layout of layer 1.
        padded = torch.nn.functional.pad(image, (0, 0, 0, 0, 0, STEM_CHANNELS - image.shape[0]))
        return stem_layout().pack(padded)

    def _set_example_pt(self):
        self._img, self._category = self.load_cifar_sample()
        return self.pack_image(self._img)

    def verify_results(self, actual, expected):
        # actual holds the class probabilities the client's post block computed
        with torch.no_grad():
            model_logits = self._model(self.normalize(self._img).to(torch.float32).unsqueeze(0))[0]
        fhe_category = CIFAR10_CLASSES[int(actual.argmax())]
        model_category = CIFAR10_CLASSES[int(model_logits.argmax())]
        print(f"[resnet20] image category: {self._category}   |   "
              f"predicted (decrypted): {fhe_category}   |   (torch model): {model_category}")
        assert fhe_category == model_category, (
            f"FHE predicted {fhe_category}, the torch model {model_category}")
