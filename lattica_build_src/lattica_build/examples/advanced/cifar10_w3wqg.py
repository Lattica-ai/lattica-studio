"""A CIFAR-10 network with one bootstrap at N = 2**15, trained for this pipeline with per-channel degree-4
activations. The stem and layers 1 and 2 are cifar10_w3wrs's, except that layer 1's conv is grouped (8 groups: output
channel o reads the 2 input channels of group o // 8), and layer 3 has no second read. Layer 3's conv (with its batch
norm, and no activation) feeds a spectrum head: per channel c, the 8 x 8 map and its guard form the slice
polynomial Z_c(Y) of 64 coefficients with Y**64 = i, and the head is linear in |Z_c(y)|**2 / 64 at the 64 roots y of
Y**64 = i, with a batch norm per feature that folds into its weights.

The pipeline runs the stem and layers 1 and 2 as cifar10_w3wrs does, up to bootstrap 2. Bootstrap 2's SlotsToCoefs
runs only S1 for layer 3's conv, which leaves Z_c at S1's points in the slots: slot 64 c + t holds Z_c(z_t), with
z_t = exp(2 pi i 5**t / 256). The head is then v * conj(v), one product, and a HomLinear, so bootstrap 2 keeps two
levels after its tails, its SlotsToCoefs two primes more than cifar10_w3wrs's, and the fresh input two of EvalMod's
primes fewer."""
import dataclasses
import json

import torch

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.examples.advanced import cifar10_w3wrs as w3wrs
from lattica_build.examples.advanced import resnet20
from lattica_build.examples.advanced.cifar10_w3wrs import CONVS, LAYOUTS, NAMES
from lattica_build.examples.advanced.resnet20 import DATA, Relus
from lattica_build.operators.arithmetic.h_const_add import HomConstAdd
from lattica_build.operators.arithmetic.h_const_mul import HomConstMul
from lattica_build.operators.arithmetic.h_mul import HomMul
from lattica_build.operators.fhe.h_fused_bootstrap import HomFusedBootstrap
from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs
from lattica_build.operators.ml.h_conv import HomConvBase
from lattica_build.operators.ml.h_linear import HomLinear
from lattica_build.operators.ml.h_nj_conv import HomNjConv
from lattica_build.operators.shape.h_slice import HomSlice
from lattica_build.operators.slots.h_conj import HomConj
from lattica_build.params.bootstrapping_params import BOOT_PRECISIONS

GROUPS = 8
SLICE = 64
# Layer 3's conv is scaled down by SHRINK, so that v * conj(v) at the bootstrap output's scale leaves the head's sums
# room in the modulus; the head's weights take SHRINK**2 back. HEAD_SCALE is the head plaintext's scale: the logits
# leave the head at 2**18 times the scale of v * conj(v) over the dropped prime, below 2**30 for logits up to 2**8.
SHRINK = 2.0 ** -8
HEAD_SCALE = 2 ** 18


class Net(torch.nn.Module):
    """The trained weights: the four convs with their batch norms, and the head's batch norm and FC."""

    def __init__(self, relus):
        super().__init__()
        channels = (3,) + tuple(out for out, _ in CONVS)
        self.convs = torch.nn.ModuleList(
            torch.nn.Conv2d(cin, cout, 3, stride, padding=1, groups=GROUPS if i == 1 else 1, bias=False)
            for i, (cin, (cout, stride)) in enumerate(zip(channels, CONVS)))
        self.norms = torch.nn.ModuleList(torch.nn.BatchNorm2d(out) for out, _ in CONVS)
        self.head = torch.nn.Module()
        self.head.norm = torch.nn.BatchNorm1d(channels[-1] * SLICE)
        self.head.fc = torch.nn.Linear(channels[-1] * SLICE, 10)
        self.relus = relus


def _dense_conv1(conv):
    """Layer 1's grouped conv as a dense one, zero between groups."""
    co, per_group = conv.weight.shape[:2]
    weight = conv.weight.new_zeros(co, per_group * GROUPS, *conv.weight.shape[2:])
    for o in range(co):
        group = o // (co // GROUPS)
        weight[o, group * per_group:(group + 1) * per_group] = conv.weight[o]
    dense = torch.nn.Conv2d(weight.shape[1], co, 3, conv.stride, bias=False)
    dense.weight.data = weight.detach()
    return dense


def _head(model):
    """The head on v * conj(v), v = SHRINK times Z_c at S1's points: slot 64 c + t holds |Z_c(z_t)|**2 SHRINK**2, and
    z_t is the head's root a = (5**t mod 256 - 1) / 4, exp(2 pi i (4 a + 1) / 256)."""
    norm, fc = model.head.norm, model.head.fc
    gain = norm.weight.detach().double() / torch.sqrt(norm.running_var.double() + norm.eps)
    weight = fc.weight.detach().double() * gain
    bias = fc.bias.detach().double() + fc.weight.detach().double() @ (
        norm.bias.detach().double() - gain * norm.running_mean.double())
    roots = torch.tensor([(pow(5, t, 4 * SLICE) - 1) // 4 for t in range(SLICE)])
    channels = weight.shape[1] // SLICE
    order = (torch.arange(channels)[:, None] * SLICE + roots[None, :]).reshape(-1)
    matrix = weight[:, order] / (SLICE * SHRINK ** 2)
    head = HomLinear(dims=tuple(matrix.shape), mul_scale=HEAD_SCALE).set_data(matrix, bias)
    head.h_weight.max_rotation_keys = 35
    return head


class _Graph(HomOp):
    def __init__(self, model, s1_levels, levels_after=2):
        """levels_after: the levels after bootstrap 2's tails, two for the square and the head."""
        super().__init__()
        relus = model.relus
        message_scale = 2 ** (BOOT_PRECISIONS["nj"].eval_mod_scale - relus.log_delta)
        self.stem_conv, self.stem_act, delta = w3wrs._stem(model)
        layout = LAYOUTS[0]
        weight, bias = w3wrs._tail(_dense_conv1(model.convs[1]), model.norms[1], relus, "L1", delta)[1]
        self.conv1 = HomNjConv(weight.shape, (layout.height, layout.width), stride=CONVS[1][1], padding=1, bias=True,
                               dense=layout.dense).set_data(weight, bias)
        self.act1, delta = w3wrs._activation_op(relus, 1)
        tail, data = w3wrs._tail(model.convs[2], model.norms[2], relus, NAMES[2], delta)
        self.slots_to_coefs = HomFusedSlotsToCoefs([tail], (6,), "natural", message_scale, LAYOUTS[1].phases,
                                                   dense=True).set_data(*data)
        coefs, delta = w3wrs._activation(relus, NAMES[2])
        # layer 3's conv and batch norm, from delta_c times layer 2's map; no activation follows
        conv, norm = model.convs[3], model.norms[3]
        weight, bias = HomConvBase._fold_batch_norm(conv.weight.detach(), None, norm.running_mean, norm.running_var,
                                                    norm.weight.detach(), norm.bias.detach(), norm.eps,
                                                    torch.ones(CONVS[3][0], dtype=torch.float64))
        self.boot2 = HomFusedBootstrap([{"kind": "conv", "stride": conv.stride[0], "s1_basis": True}], s1_levels,
                                       relus.s_max, relus.log_delta, LAYOUTS[2].phases, message_scale, dense=True,
                                       levels_after=levels_after).set_data(
            coefs, weight / delta[None, :, None, None] * SHRINK, bias * SHRINK)
        self.conj = HomConj()
        self.square = HomMul()
        self.head = _head(model)

    def forward(self, x: HomValue) -> HomValue:
        v = self.boot2(self.slots_to_coefs(self.act1(self.conv1(self.stem_act(self.stem_conv(x))))))
        return self.head(self.square(v, self.conj(v)))


class Pipeline(w3wrs.Pipeline):
    RELUS = Relus.from_json(DATA / "cifar10_w3wqg.json")
    WEIGHTS = DATA / "cifar10_w3wqg.pt"
    NET = Net

    def build_graph(self):
        return _Graph(self._model, self.S1_LEVELS)

    def build_params(self):
        # two of EvalMod's primes fewer than cifar10_w3wrs's input, so the fresh input is encrypted at the scale of the
        # StC primes its first levels drop
        params = super().build_params()
        return dataclasses.replace(params, input_eval_primes=params.input_eval_primes - 2, pt_scale=2 ** 26)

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
