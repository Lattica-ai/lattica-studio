"""cifar10_w3wrs on BATCH images in one query, with every image's logits gathered into one ciphertext.

The client encrypts the images as one (BATCH, n) input. The server joins image p and image BATCH / 2 + p into one
ciphertext z = a + i b, whose slots hold image a's values in their real parts and image b's in their imaginary parts,
so the stem's conv and layer 1's conv run on BATCH / 2 ciphertexts: a conv with real weights maps a + i b to
conv(a) + i conv(b). Before each activation HomSplitRealImag separates the two images (one conjugation): with the
conv's weights halved and its bias removed, it returns [W a, W b] exactly, and the bias moves into the activation,
channel c's polynomial p_c(u) becoming p_c(u + bias_c). The batch is then (2, BATCH / 2), image e BATCH / 2 + p at
index (e, p). From layer 1's activation on, the ops take the batch as axes between their own leading axes and the
slots.

The head leaves each image's 10 logits in a period of PERIOD slots, repeated over the ring. HomPeriodicExtend views that
period repeated over the result's slots, a mask keeps image b's copy at slots [PERIOD b, PERIOD b + 10), and the sum
over the images adds the BATCH masked ciphertexts into one: image b's class c is slot PERIOD b + c of the result."""
import math

import numpy as np
import torch

from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.examples.advanced import cifar10_w3wrs as w3wrs
from lattica_build.examples.advanced import resnet20
from lattica_build.operators.arithmetic.h_axis_sum import HomAxisSum
from lattica_build.operators.arithmetic.h_const_add import HomConstAdd
from lattica_build.operators.arithmetic.h_const_mul import HomConstMul
from lattica_build.operators.shape.h_reshape import HomReshape
from lattica_build.operators.shape.h_unsqueeze import HomUnsqueeze
from lattica_build.operators.slots.h_real_imag import HomCombineRealImag, HomSplitRealImag
from lattica_build.operators.slots.h_periodic_extend import HomPeriodicExtend

N_CLASSES = 10
# The head's slot period: the 10 classes, padded to a power of 2
PERIOD = 16


def _chebyshev_shifted(coefs, shift):
    """Chebyshev coefficients of q(u) = p(u + shift), p given by its coefficients coefs (..., d + 1), lowest degree
    first, and shift broadcasting against coefs[..., 0]. q has p's degree d, so its values at the d + 1 Chebyshev
    nodes x_j determine it: q's coefficients solve V q = p(x + shift), V[j, k] = T_k(x_j)."""
    degree = coefs.shape[-1] - 1
    nodes = torch.cos(math.pi * (torch.arange(degree + 1, dtype=torch.float64) + 0.5) / (degree + 1))
    x = nodes + shift[..., None]
    t_prev, t = torch.ones_like(x), x
    values = coefs[..., :1] * t_prev + coefs[..., 1:2] * t
    for k in range(2, degree + 1):
        t_prev, t = t, 2 * x * t - t_prev
        values = values + coefs[..., k:k + 1] * t
    vander = torch.from_numpy(np.polynomial.chebyshev.chebvander(nodes.numpy(), degree))
    shifted = torch.linalg.solve(vander, values.unsqueeze(-1)).squeeze(-1)
    # a shift leaves the u^d term, and so the T_d coefficient, unchanged; copying it keeps it bit-identical across
    # polynomials, which keeps the activation's T_4 coefficient one number for all
    shifted[..., -1] = coefs[..., -1]
    return shifted


def _bias_into_activation(conv, activation, layout):
    """Halves conv's weight and moves its bias into the activation's per-slot polynomials."""
    weight, bias = conv.data
    conv.set_data(weight / 2, torch.zeros_like(bias))
    shift = layout.pack_channels(bias).reshape(layout.slots_shape)
    activation.set_data(_chebyshev_shifted(activation.data, shift))


class BatchOps:
    """The batch ops of a graph with cifar10_w3wrs's stem and layer 1 (stem_conv, stem_act, conv1, act1): the joins
    and splits of the image pairs, and the gathering of the logits."""

    def add_batch_ops(self, batch):
        _bias_into_activation(self.stem_conv, self.stem_act, w3wrs.LAYOUTS[0])
        _bias_into_activation(self.conv1, self.act1, w3wrs.LAYOUTS[1])
        self.join_parts, self.split = HomCombineRealImag(), HomSplitRealImag()
        self.logits_axis = HomUnsqueeze(dim=-2)
        self.merge_batch = HomReshape((batch, N_CLASSES))
        self.add_placing(batch)

    def add_placing(self, batch):
        """The ops that give each image's logits their own place in the result and sum over the images: the period
        repeated over the result's slots, a mask that keeps image b's copy, and the sum."""
        # BATCH periods, padded to a power of 2
        length = PERIOD * 2 ** (batch - 1).bit_length()
        self.repeat = HomPeriodicExtend(length)
        mask = torch.zeros(batch, length // PERIOD, PERIOD)
        mask[torch.arange(batch), torch.arange(batch), :N_CLASSES] = 1
        self.place = HomConstMul(dims=(batch, length)).set_data(mask.reshape(batch, length))
        self.gather = HomAxisSum(dim=0)

    def stem_and_layer1(self, x: HomValue) -> HomValue:
        """The stem and layer 1 on the batch x, as two images per ciphertext until each activation splits them."""
        halves = self.split(self.stem_conv(self.join_parts(x)))
        return self.act1(self.split(self.conv1(self.join_parts(self.stem_act(halves)))))

    def gather_logits(self, logits: HomValue) -> HomValue:
        """Every image's logits in one ciphertext, each at the place add_placing's ops give it."""
        return self.gather(self.place(self.repeat(self.merge_batch(logits))))


class _Graph(BatchOps, w3wrs._Graph):
    def __init__(self, model, s1_levels, batch):
        super().__init__(model, s1_levels)
        self.add_batch_ops(batch)

    def forward(self, x: HomValue) -> HomValue:
        # the SlotsToCoefs returns layer 2's conv and layer 3's second read
        y = self.slots_to_coefs(self.stem_and_layer1(x))
        return self.gather_logits(self.head(self.logits_axis(self.boot3(self.boot2(y[0]) + y[1]))))


class Pipeline(w3wrs.Pipeline):
    # Images per query, an even number: the server joins them in pairs
    BATCH = 100

    def build_graph(self):
        return _Graph(self._model, self.S1_LEVELS, self.BATCH)

    def _set_example_pt(self):
        self._imgs = [self.load_cifar_sample() for _ in range(self.BATCH)]
        return torch.stack([self.pack_image(img) for img, _ in self._imgs])

    def build_pipeline(self):
        self._model = self._load_model()
        scale, shift = resnet20._normalization(self.pack_image)
        # The constants are the same for every image, so one copy of them broadcasts over the batch.
        dims = (1, scale.shape[-1])
        return HomomorphicPipeline(
            client_pre=[HomConstMul(dims=dims).set_data(scale[None]), HomConstAdd(dims=dims).set_data(shift[None])],
            hom=self.build_graph(), client_post=[], input_shape=(self.BATCH, scale.shape[-1]))
