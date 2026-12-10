"""resnet20_nj retrained for degree-3 ReLUs, on a chain of 8 words: per channel ReLU polynomials of degree 3 (2
levels), trained together with the conv, batch-norm and FC weights to match the exact-ReLU model's class probabilities
on the CIFAR-10 training images (92.35% on the test set). The deltas follow the retrained network: each is 1 / the
channel's largest |y| on the 45,000 training images that are not held out. Each bootstrap's S1 has two levels."""
from lattica_build.examples.advanced import resnet20_nj
from lattica_build.examples.advanced.resnet20_nj import DATA, NjRelus


class Pipeline(resnet20_nj.Pipeline):
    RELUS = NjRelus.from_json(DATA / "resnet20_nj_retrained.json")
    BOOT_PRECISION = "nj8"
    WEIGHTS = DATA / "resnet20_nj_retrained.pt"
