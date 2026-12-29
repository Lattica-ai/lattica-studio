"""See `examples/README.md` for usage details."""
from __future__ import annotations
import gzip
import struct
from pathlib import Path
import torch
from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.base_classes.pipeline_wrapper import PipelineWrapper
from lattica_build.examples.downloads import fetch
from lattica_build.operators.arithmetic.h_const_add import HomConstAdd
from lattica_build.operators.arithmetic.h_const_mul import HomConstMul
from lattica_build.operators.client_ops import Softmax
from lattica_build.operators.composite.sequential import SequentialHomOp
from lattica_build.operators.ml.h_linear import HomLinear
from lattica_build.operators.ml.h_mat_mul import HomMatMul
from lattica_build.operators.polynomials.h_square import HomSquare
from lattica_build.operators.shape.h_reshape import HomReshape
from lattica_build.params.params import DecompositionType, HomParams, SecurityPreset

IMAGE_SIZE, CROP, POOL = 28, 20, 2
MEAN, STD = 0.1307, 0.3081    # of the MNIST training set
# One 61-bit limb holds the logits at 2^(2 * (14 + 8) + 8) = 2^52. The weights are multiples of 1 / WEIGHT_SCALE,
# so the pipeline computes exactly the clear model.
INPUT_SCALE, WEIGHT_SCALE = 2 ** 14, 2 ** 8
# The declared accuracy of the class probabilities: one limb's noise moved them by at most 0.075 over 30 queries
# of the 10,000 test images.
ACCURACY = 2 ** -3
# The MNIST test set on PyTorch's mirror: each file with its SHA-256
MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
TEST_IMAGES = ("t10k-images-idx3-ubyte.gz", "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6")
TEST_LABELS = ("t10k-labels-idx1-ubyte.gz", "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6")


def crop_and_average() -> torch.Tensor:
    """The client's 20 x 20 centre crop and 2 x 2 average, as a [100, 784] matrix."""
    pixels = torch.eye(IMAGE_SIZE ** 2).reshape(-1, 1, IMAGE_SIZE, IMAGE_SIZE)
    start = (IMAGE_SIZE - CROP) // 2
    cropped = pixels[..., start:start + CROP, start:start + CROP]
    return torch.nn.functional.avg_pool2d(cropped, POOL).flatten(1).T


def load_test_set() -> tuple[torch.Tensor, torch.Tensor]:
    """The MNIST test set, downloaded once (fetch): images [10000, 1, 1, 784] with pixels in [0, 1], and their
    labels."""
    images, labels = (gzip.decompress(fetch(MNIST_URL + name, sha256).read_bytes())
                      for name, sha256 in (TEST_IMAGES, TEST_LABELS))
    count = struct.unpack('>I', images[4:8])[0]
    images = torch.frombuffer(bytearray(images[16:]), dtype=torch.uint8).reshape(count, 1, 1, IMAGE_SIZE ** 2)
    return images.float() / 255, torch.frombuffer(bytearray(labels[8:]), dtype=torch.uint8).long()


def _load_model_weights() -> tuple[torch.Tensor, torch.Tensor]:
    """The packaged weights, [32, 100] and [10, 32]."""
    model_path = Path(__file__).with_name('data') / 'mnist_fc_model.pt'
    model = torch.load(model_path, weights_only=True, map_location='cpu')
    return (model['l1.weight'], model['l2.weight'])


class Pipeline(PipelineWrapper):
    """A batch of 28 x 28 images through FC -> square -> FC.

    The input is pixels in [0, 1]. The client normalizes them, averages each image's 20 x 20 centre over 2 x 2
    blocks into 100 values, and applies the final softmax. The images lie along the slots, so each value is one
    ciphertext and every weight is a scalar shared by the batch.
    """

    def __init__(self, batch_size: int = 100) -> None:
        self.batch_size = batch_size
        self.input_shape = (batch_size, 1, 1, IMAGE_SIZE ** 2)

    def build_pipeline(self) -> HomomorphicPipeline:
        """FC -> square -> FC, with the client's normalization, crop and average, and softmax."""
        fc1_weight, fc2_weight = _load_model_weights()
        shrink = crop_and_average()
        return HomomorphicPipeline(
            client_pre=[
                HomConstMul(dims=(1,)).set_data(1.0 / STD),
                HomConstAdd(dims=(1,)).set_data(-MEAN / STD),
                HomReshape(self.input_shape),
                HomMatMul(shrink.shape).set_data(shrink),
                HomReshape((self.batch_size, 1, 1, shrink.shape[0])),
            ],
            hom=SequentialHomOp(
                HomLinear(fc1_weight.shape, bias=False, with_modswitch=False,
                          mul_scale=WEIGHT_SCALE).set_data(fc1_weight),
                HomSquare(with_modswitch=False),
                HomLinear(fc2_weight.shape, bias=False, with_modswitch=False,
                          mul_scale=WEIGHT_SCALE).set_data(fc2_weight),
            ),
            client_post=[Softmax(-1)],
            n_axis=0,
            input_shape=self.input_shape,
            verification_data={"accuracy": ACCURACY},
        )

    def build_params(self) -> HomParams:
        """
        ========== shape progression ============
        @ denotes the n-axis
        pt:  [@batch, 1,  1,  784]
        vec:             [100, 784]   on the client: crop and average
        pt:  [@batch, 1,  1,  100]
        vec:             [32, 100]
        pt:  [@batch, 1,  32]
        vec:         [10, 32]
        pt:  [@batch, 10]

        The one multiplication needs one key switch: BV digits in base 2^22 give a 4-digit square key.
        A small batch repeats to fill the slots (n_slots).
        """
        preset = SecurityPreset.N12_UNIFORM_TERNARY
        return HomParams(
            full_q_list_precision=((61,),),
            preset=preset,
            pt_scale=INPUT_SCALE,
            decomposition_type=DecompositionType.BV,
            bv_gadget_bits=22,
            n_slots=min(2 ** (preset.log_n - 1), 2 ** (self.batch_size - 1).bit_length()),
        )

    def _set_example_pt(self) -> torch.Tensor:
        """A random batch of the test set; its labels go to display_results."""
        images, labels = load_test_set()
        picked = torch.randperm(len(labels))[:self.batch_size]
        self.ground_truth = labels[picked]
        return images[picked]

    def verify_results(self, actual: torch.Tensor, expected: torch.Tensor) -> None:
        # Predictions may differ where the clear model's top two probabilities are within 2 * ACCURACY.
        torch.testing.assert_close(actual, expected, rtol=0, atol=ACCURACY)

    def display_results(self, actual: torch.Tensor, expected: torch.Tensor) -> None:
        correct = (actual.argmax(dim=-1) == self.ground_truth).sum().item()
        print(f'Accuracy: {correct} / {self.batch_size} ({correct / self.batch_size:.1%})')
