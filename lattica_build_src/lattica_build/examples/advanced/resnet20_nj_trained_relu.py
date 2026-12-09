"""resnet20_nj with trained ReLUs, on a chain of 8 words: the same network and deltas, and per channel ReLU
polynomials of lower degree whose coefficients were trained, the network frozen, to match the exact-ReLU model's class
probabilities on the CIFAR-10 training images (93.25% on the test set). Each bootstrap's ReLU has degree 7 (3 levels)
and S1 one level; the stem's ReLU has degree 3, so the stem fits the input's 5 levels."""
from lattica_build.examples.advanced import resnet20_nj
from lattica_build.examples.advanced.resnet20_nj import DATA, NjRelus


class Pipeline(resnet20_nj.Pipeline):
    RELUS = NjRelus.from_json(DATA / "resnet20_nj_trained_relu.json")
    S1_LEVELS = (7,)
    BOOT_PRECISION = "nj8"
