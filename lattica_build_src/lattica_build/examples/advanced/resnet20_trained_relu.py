"""resnet20 with trained ReLUs, on a chain of 8 words: the same network and deltas, and per channel ReLU
polynomials of lower degree whose coefficients were trained, the network frozen, to match the exact-ReLU model's class
probabilities on the CIFAR-10 training images (93.25% on the test set). Each bootstrap's ReLU has degree 7 (3 levels)
and S1 one level; the stem's ReLU has degree 3, so the stem fits the input's 5 levels."""
from lattica_build.examples.advanced import resnet20
from lattica_build.examples.advanced.resnet20 import DATA, Relus


class Pipeline(resnet20.Pipeline):
    RELUS = Relus.from_json(DATA / "resnet20_trained_relu.json")
    S1_LEVELS = (7,)
    BOOT_PRECISION = "nj8"
