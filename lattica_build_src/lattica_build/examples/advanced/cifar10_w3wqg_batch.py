"""cifar10_w3wqg on BATCH images in one query, batched as cifar10_w3wrs_batch: the server joins the images in pairs
for the stem's conv and layer 1's conv, splits them before each activation, runs the rest on batch axes, and gathers
every image's logits into one ciphertext (image b's class c at slot PERIOD b + c). The gathering's mask takes a
level after the head, so bootstrap 2 keeps three levels after its tails, one StC prime more than cifar10_w3wqg's, and
the fresh input holds one of EvalMod's primes fewer."""
import dataclasses

from lattica_build.base_classes.hom_value import HomValue
from lattica_build.examples.advanced import cifar10_w3wqg as w3wqg
from lattica_build.examples.advanced import cifar10_w3wrs_batch as batched


class _Graph(batched.BatchOps, w3wqg._Graph):
    def __init__(self, model, s1_levels, batch):
        super().__init__(model, s1_levels, levels_after=3)
        self.add_batch_ops(batch)

    def forward(self, x: HomValue) -> HomValue:
        v = self.boot2(self.slots_to_coefs(self.stem_and_layer1(x)))
        return self.gather_logits(self.head(self.logits_axis(self.square(v, self.conj(v)))))


class Pipeline(batched.Pipeline, w3wqg.Pipeline):
    def build_graph(self):
        return _Graph(self._model, self.S1_LEVELS, self.BATCH)

    def build_params(self):
        params = super().build_params()
        return dataclasses.replace(params, input_eval_primes=params.input_eval_primes - 1)
