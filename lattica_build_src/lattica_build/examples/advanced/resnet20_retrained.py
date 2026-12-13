"""resnet20 retrained for degree-3 ReLUs, on a chain of 8 words: per channel ReLU polynomials of degree 3 (2
levels), trained together with the conv, batch-norm and FC weights to match the exact-ReLU model's class probabilities
on the CIFAR-10 training images (92.35% on the test set). The deltas follow the retrained network: each is 1 / the
channel's largest |y| on the 45,000 training images that are not held out. Each bootstrap's S1 has two levels."""
from lattica_build.examples.advanced import resnet20
from lattica_build.examples.advanced.resnet20 import DATA, Relus


class Pipeline(resnet20.Pipeline):
    RELUS = Relus.from_json(DATA / "resnet20_retrained.json")
    BOOT_PRECISION = "nj8"
    WEIGHTS = DATA / "resnet20_retrained.pt"
