"""cifar10_w3wqg on BATCH images in one query, with every image's logits gathered into one ciphertext.

The client encrypts the images as one (BATCH, n) input. The server joins image p and image BATCH / 2 + p into one
ciphertext z = a + i b, whose slots hold image a's values in their real parts and image b's in their imaginary parts,
so the stem's conv and layer 1's conv run on BATCH / 2 ciphertexts: a conv with real weights maps a + i b to
conv(a) + i conv(b). Before each activation HomSplitRealImag separates the two images (one conjugation): with the
conv's weights halved and its bias removed, it returns [W a, W b] exactly, and the bias moves into the activation,
channel c's polynomial p_c(u) becoming p_c(u + bias_c). The batch is then (2, BATCH / 2), image e BATCH / 2 + p at
index (e, p). After layer 1's activation the server joins the two images again: layer 2's map has no guard
(cifar10_w3wqg), so its conv, inside SlotsToCoefs, maps a + i b to map_a + i map_b, and the bootstrap's ModRaise and
CoefsToSlots run on BATCH / 2 ciphertexts. CoefsToSlots separates the two images. Once v * conj(v) gives real
power spectra, the server pairs them again for one matrix multiplication per pair, then splits the scores back
into the original image order.

After the head, image b's ciphertext holds its logits in a period of PERIOD slots, so its plaintext is a polynomial
in W**(n / PERIOD), with W the ring's variable and n the ring's slots. The server multiplies it by W**b, which is an
exact plaintext at scale 1 and takes no level, and adds the BATCH products: the result's plaintext is
sum_b W**b logits_b, and BATCH is at most n / PERIOD. Slot j of the ring holds a polynomial's value at
w_j = exp(2 pi i 5**j / (4 n)), so slot PERIOD k + c of the result is sum_b w_(PERIOD k + c)**b logits_b[c]. For each
class c these are n / PERIOD equations in the images' logits, with a matrix that is sqrt(n / PERIOD) times a unitary
one: Pipeline.logits solves them on the decrypted result."""
import math

import numpy as np
import torch

from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.examples.advanced import cifar10_w3wqg as w3wqg
from lattica_build.examples.advanced import resnet20
from lattica_build.operators.arithmetic.h_const_add import HomConstAdd
from lattica_build.operators.arithmetic.h_const_mul import HomConstMul
from lattica_build.operators.ml.h_mat_mul import HomMatMul
from lattica_build.operators.shape.h_reshape import HomReshape
from lattica_build.operators.shape.h_unsqueeze import HomUnsqueeze
from lattica_build.operators.slots.h_periodic_extend import HomPeriodicExtend
from lattica_build.operators.slots.h_real_imag import HomCombineRealImag, HomSplitRealImag

N_CLASSES = 10
# The head's slot period: the 10 classes, padded to a power of 2
PERIOD = 16
N_SLOTS = resnet20.N // 2


def _powers(batch):
    """W**b at every slot of the ring, for b < batch: [batch, N_SLOTS], entry (b, j) is w_j**b. The exponents
    b 5**j are reduced mod 4 N_SLOTS as integers, so each entry is exact to the float's precision."""
    roots = torch.tensor([pow(5, j, 4 * N_SLOTS) for j in range(N_SLOTS)])
    exponents = torch.arange(batch)[:, None] * roots[None, :] % (4 * N_SLOTS)
    return torch.exp(2j * math.pi * exponents.double() / (4 * N_SLOTS))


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


class _Graph(w3wqg._Graph):
    def __init__(self, model, s1_levels, batch):
        super().__init__(model, s1_levels, pairs=True)
        if batch > N_SLOTS // PERIOD:
            raise ValueError(f"cifar10_w3wqg_batch gathers at most {N_SLOTS // PERIOD} images; got {batch}.")
        _bias_into_activation(self.stem_conv, self.stem_act, w3wqg.LAYOUTS[0])
        _bias_into_activation(self.conv1, self.act1, w3wqg.LAYOUTS[1])
        self.join_parts, self.split = HomCombineRealImag(), HomSplitRealImag()
        self.logits_axis = HomUnsqueeze(dim=-2)
        self.merge_batch = HomReshape((batch, N_CLASSES))
        # The constant holds W**b at all the ring's slots: a plaintext with w_j**b at some slots and zero at the
        # others is not W**b
        self.repeat = HomPeriodicExtend(N_SLOTS)
        self.gather = HomMatMul(dims=(batch, N_SLOTS), mul_axis=0, with_modswitch=False, pt_scale=1).set_data(
            _powers(batch))

    def forward(self, x: HomValue) -> HomValue:
        halves = self.split(self.stem_conv(self.join_parts(x)))
        halves = self.act1(self.split(self.conv1(self.join_parts(self.stem_act(halves)))))
        v = self.bootstrap(self.slots_to_coefs(self.join_parts(halves)))
        power_pair = self.join_parts(self.square(v, self.conj(v)))
        logits = self.split(self.head(self.logits_axis(power_pair)))
        return self.gather(self.repeat(self.merge_batch(logits)))


class Pipeline(w3wqg.Pipeline):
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

    @classmethod
    def logits(cls, result):
        """The images' logits [BATCH, N_CLASSES] from the query's decrypted result, a vector of N_SLOTS values.
        With A_c[k, b] = w_(PERIOD k + c)**b, the result's slots of class c are A_c logits[:, c], and the columns of
        A_c are orthogonal with norm sqrt(N_SLOTS / PERIOD): logits[:, c] = conj(A_c).T result_c PERIOD / N_SLOTS."""
        mixed = torch.as_tensor(result).to(torch.complex128).reshape(N_SLOTS // PERIOD, PERIOD)
        powers = _powers(cls.BATCH).reshape(cls.BATCH, N_SLOTS // PERIOD, PERIOD)
        return (torch.einsum("bkc,kc->bc", powers.conj(), mixed).real * PERIOD / N_SLOTS)[:, :N_CLASSES]

    def verify_results(self, actual, expected):
        with torch.no_grad():
            model = self._model(torch.stack([self.normalize(img) for img, _ in self._imgs])).argmax(-1)
        predicted = self.logits(actual).argmax(-1)
        assert torch.equal(predicted, model), f"FHE predicted {predicted.tolist()}, the torch model {model.tolist()}"
