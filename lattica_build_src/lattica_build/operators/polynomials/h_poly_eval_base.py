"""See `operators/polynomials/README.md` for usage details."""

import math
from typing import Sequence

import torch

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue
from lattica_build.params.level_and_scale_tracing import infer_optional_modswitch, infer_modswitch_by_num_levels
from lattica_build.serialization.hom_op_pb2 import HomOpType

class HomPolyEvalBase(HomOp):
    """Base polynomial evaluation operator.

    This base op evaluates packed Chebyshev-like coefficient tensors over the
    input ciphertext and infers level consumption from polynomial degree.

    Args:
        coefs: Chebyshev coefficients, lowest degree first. Leading dimensions are treated as batch
            dimensions and are prepended to the output shape.
        left: Lower bound of the approximation interval.
        right: Upper bound of the approximation interval.
        tol: Numerical tolerance for interval-rescale decisions.
        rows_budget: Optional allowed modulus rows for internal modswitch.
        target_output_scale: Optional plaintext scale of the output: the coefficients
            are scaled so that the output lands on it.
    """

    OP_TYPE = HomOpType.PolyEval

    def __init__(
        self,
        coefs,
        left: float = -1,
        right: float = 1,
        tol: float = 1e-8,
        rows_budget: Sequence[int] | None = None,
        target_output_scale: int | None = None,
    ) -> None:
        super().__init__()
        coefs_tensor = torch.as_tensor(coefs)
        if coefs_tensor.is_complex():
            raise ValueError("Polynomial coefficients must be real")
        self.coefs = coefs
        self._degree = coefs_tensor.shape[-1] - 1
        self.left = left
        self.right = right
        self.tol = tol
        self.rows_budget = rows_budget
        self.target_output_scale = target_output_scale

    def infer_output_shape(self, input: HomValue, **kwargs) -> HomValue:
        coef_batch_shape = tuple(torch.as_tensor(self.coefs).shape[:-1])
        output_shape = coef_batch_shape + input.tensor_shape
        if input.n_axis is None:
            return input.make_copy(tensor_shape=output_shape)
        return input.make_copy(
            tensor_shape=output_shape,
            n_axis=input.n_axis + len(coef_batch_shape),
        )

    def forward_clear(self, input):
        coefs = torch.as_tensor(self.coefs, dtype=input.dtype, device=input.device)
        # every polynomial over the whole input: the batch axes come first
        return self._clenshaw(input, coefs.reshape(coefs.shape[:-1] + (1,) * input.ndim + coefs.shape[-1:]))

    def _clenshaw(self, input, coefs):
        """sum_k coefs[..., k] T_k(x), with x the input mapped from [left, right] to [-1, 1] and coefs[..., k]
        broadcasting against it."""
        x = input * (2 / (self.right - self.left))
        x = x + (-(self.right + self.left) / (self.right - self.left))
        b_next = torch.zeros_like(x)
        b_curr = torch.zeros_like(x)
        for coefficient in reversed(coefs.unbind(-1)):   # highest degree first
            b_next, b_curr = b_curr, 2 * x * b_curr - b_next + coefficient
        return b_curr - x * b_next

    def _infer_polynomial(self, hom_params, input: HomValue) -> HomValue:
        # the backend's depth-optimal tree, at every degree
        return infer_modswitch_by_num_levels(hom_params, input, num_levels=math.ceil(math.log2(self._degree + 1)),
                                             rows_budget=self.rows_budget, target_output_scale=self.target_output_scale)

    def infer_output_level_and_scale(
        self,
        input: HomValue,
        hom_params=None,
        **kwargs,
    ) -> HomValue:
        needs_rescale = (not self.left == -1) or not self.right == 1
        x_rescale_mul = 2 / (self.right - self.left)
        if needs_rescale and abs(x_rescale_mul - 1) > self.tol:
            input = infer_optional_modswitch(
                hom_params,
                input,
                with_modswitch=True,
                rows_budget=self.rows_budget,
                op_scale_up=None,
            )

        return self._infer_polynomial(hom_params, input)
