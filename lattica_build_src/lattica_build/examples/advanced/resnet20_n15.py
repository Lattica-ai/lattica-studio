"""ResNet-20 at N = 2**15: resnet20's graph, a bootstrap before every ReLU, with osmr/pytorchcv's weights (94.03% on
the CIFAR-10 test set), a degree-14 ReLU fitted per channel, and the "low" bootstrap. The stem runs without a
bootstrap, on the input's levels and the StC rows the input also holds."""
import json
from pathlib import Path

import torch

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.examples.advanced import resnet20
from lattica_build.operators.ml.h_mux_conv import MuxLayout
from lattica_build.operators.polynomials.h_poly_eval_elementwise import HomPolyEvalElementwise
from lattica_build.params.params import HomParams

N = 2 ** 15
PT_SCALE = 2 ** 26
# 5 levels after each bootstrap: a degree-14 ReLU (4) and a conv (1), on 26-bit primes. The fifth is the 26-bit prime
# the "low" bootstrap's base word holds, so the conv, the last level, runs on one limb.
Q_LIST_PRECISION = ((52, 26), (52, 26))
# 4 special primes of 57 bits: 3 digits, and every key within the 128-bit bound at N = 2**15
N_SPECIAL_PRIMES = 4
SPECIAL_PRIME_BITS = 57

# Per ReLU position ("stem", "L{layer}B{block}r{1|2}") and per channel c: the scale delta_c = 1 / (the channel's largest
# |y| on the 45,000 CIFAR-10 training images that are not held out), which the conv before the ReLU folds in, and the
# Chebyshev coefficients (T0, T2, ..., T14) of an even degree-14 polynomial p_c(u) for |u|: a least-squares fit on that
# channel's recorded inputs u = delta_c * y, plus 1e-3 of a uniform weight over [0, 1.3], which keeps p_c bounded a
# little beyond the largest input. No labels and no training: the fit only follows the inputs the channel sees.
RELU = json.loads((Path(__file__).parent / "data" / "resnet20_relu_per_channel_deg14.json").read_text())
DELTA_INITIAL = torch.tensor(RELU["stem"]["delta"], dtype=torch.float64)
DELTAS = [[[torch.tensor(RELU[f"L{layer}B{block}r{r}"]["delta"], dtype=torch.float64) for r in (1, 2)]
           for block in (1, 2, 3)] for layer in (1, 2, 3)]


class _ReLU(HomOp):
    """max(0, y) = u / (2 delta_c) + |u| / (2 delta_c) for u = delta_c * y in channel c, with |u| from the channel's
    fit: one degree-14 polynomial per channel, its coefficients over the channel's slots of the position's map."""

    def __init__(self, name: str, delta: torch.Tensor):
        super().__init__()
        layout = MuxLayout(*(resnet20.STEM_LAYOUT if name == "stem" else resnet20.LAYER_OUT[int(name[1])]))
        even = torch.tensor(RELU[name]["coefs"], dtype=torch.float64)          # [C, 8]: T0, T2, ..., T14
        coefs = torch.zeros(len(delta), 15, dtype=torch.float64)
        coefs[:, ::2] = even
        coefs[:, 1] = 1
        coefs /= 2 * delta[:, None]
        slots = torch.stack([layout.pack_channels(coefs[:, k]) for k in range(15)], dim=-1)   # [period, 15]
        self.relu = HomPolyEvalElementwise(dims=slots.shape).set_data(slots)

    def forward(self, x: HomValue) -> HomValue:
        return self.relu(x)


class Pipeline(resnet20.Pipeline):
    def _load_model(self):
        # chenyaofo's cifar10_resnet20 architecture with osmr/pytorchcv's resnet20_cifar10 weights (MIT), keys renamed
        model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet20", pretrained=False, verbose=False)
        model.load_state_dict(torch.load(Path(__file__).parent / "data" / "resnet20_cifar10_pytorchcv.pt",
                                         map_location="cpu"))
        model.eval()
        return model

    def build_graph(self):
        return resnet20._MuxResnetGraph(self._model, _ReLU, DELTA_INITIAL, DELTAS, stem_bootstrap=False)

    def build_params(self):
        return HomParams(full_q_list_precision=Q_LIST_PRECISION, n=N, pt_scale=PT_SCALE, sk_hw=1024,
                         num_special_primes=N_SPECIAL_PRIMES, special_prime_bits=SPECIAL_PRIME_BITS,
                         n_slots=resnet20.SUBRING_SLOTS, boot_precision="low", input_holds_stc_rows=True)
