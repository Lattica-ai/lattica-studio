"""cifar10_w3wqg on BATCH images in one query, batched as cifar10_w3wrs_batch: the server joins the images in pairs
for the stem's conv and layer 1's conv, splits them before each activation, runs the rest on batch axes, and gathers
every image's logits into one ciphertext. The gathering takes no level, so the moduli are cifar10_w3wqg's.

After the head, image b's ciphertext holds its logits in a period of PERIOD slots, so its plaintext is a polynomial
in W**(n / PERIOD), with W the ring's variable and n the ring's slots. The server multiplies it by W**b, which is an
exact plaintext at scale 1, and adds the BATCH products: the result's plaintext is sum_b W**b logits_b, and BATCH is
at most n / PERIOD. Slot j of the ring holds a polynomial's value at w_j = exp(2 pi i 5**j / (4 n)), so slot
PERIOD k + c of the result is sum_b w_(PERIOD k + c)**b logits_b[c]. For each class c these are n / PERIOD equations
in the images' logits, with a matrix that is sqrt(n / PERIOD) times a unitary one: Pipeline.logits solves them on
the decrypted result."""
import math

import torch

from lattica_build.base_classes.hom_value import HomValue
from lattica_build.examples.advanced import cifar10_w3wqg as w3wqg
from lattica_build.examples.advanced import cifar10_w3wrs_batch as batched
from lattica_build.examples.advanced import resnet20
from lattica_build.examples.advanced.cifar10_w3wrs_batch import N_CLASSES, PERIOD
from lattica_build.operators.ml.h_mat_mul import HomMatMul
from lattica_build.operators.slots.h_periodic_extend import HomPeriodicExtend

N_SLOTS = resnet20.N // 2


def _powers(batch):
    """W**b at every slot of the ring, for b < batch: [batch, N_SLOTS], entry (b, j) is w_j**b. The exponents
    b 5**j are reduced mod 4 N_SLOTS as integers, so each entry is exact to the float's precision."""
    roots = torch.tensor([pow(5, j, 4 * N_SLOTS) for j in range(N_SLOTS)])
    exponents = torch.arange(batch)[:, None] * roots[None, :] % (4 * N_SLOTS)
    return torch.exp(2j * math.pi * exponents.double() / (4 * N_SLOTS))


class _Graph(batched.BatchOps, w3wqg._Graph):
    def __init__(self, model, s1_levels, batch):
        super().__init__(model, s1_levels)
        self.add_batch_ops(batch)

    def add_placing(self, batch):
        if batch > N_SLOTS // PERIOD:
            raise ValueError(f"cifar10_w3wqg_batch gathers at most {N_SLOTS // PERIOD} images; got {batch}.")
        # The constant holds W**b at all the ring's slots: a plaintext with w_j**b at some slots and zero at the
        # others is not W**b
        self.repeat = HomPeriodicExtend(N_SLOTS)
        self.gather = HomMatMul(dims=(batch, N_SLOTS), mul_axis=0, with_modswitch=False, pt_scale=1).set_data(
            _powers(batch))

    def gather_logits(self, logits: HomValue) -> HomValue:
        return self.gather(self.repeat(self.merge_batch(logits)))

    def forward(self, x: HomValue) -> HomValue:
        v = self.boot2(self.slots_to_coefs(self.stem_and_layer1(x)))
        return self.gather_logits(self.head(self.logits_axis(self.square(v, self.conj(v)))))


class Pipeline(batched.Pipeline, w3wqg.Pipeline):
    def build_graph(self):
        return _Graph(self._model, self.S1_LEVELS, self.BATCH)

    @classmethod
    def logits(cls, result):
        """The images' logits [BATCH, N_CLASSES] from the query's decrypted result, a vector of N_SLOTS values.
        With A_c[k, b] = w_(PERIOD k + c)**b, the result's slots of class c are A_c logits[:, c], and the columns of
        A_c are orthogonal with norm sqrt(N_SLOTS / PERIOD): logits[:, c] = conj(A_c).T result_c PERIOD / N_SLOTS."""
        mixed = torch.as_tensor(result).to(torch.complex128).reshape(N_SLOTS // PERIOD, PERIOD)
        powers = _powers(cls.BATCH).reshape(cls.BATCH, N_SLOTS // PERIOD, PERIOD)
        return (torch.einsum("bkc,kc->bc", powers.conj(), mixed).real * PERIOD / N_SLOTS)[:, :N_CLASSES]
