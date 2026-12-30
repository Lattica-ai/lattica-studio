"""See `operators/polynomials/README.md` for usage details."""

import math
from decimal import Decimal
from typing import Sequence

import torch

from lattica_build.base_classes.hom_value import HomValue, TensorShape
from lattica_build.operators.polynomials.h_poly_eval_base import HomPolyEvalBase
from lattica_build.params.level_and_scale_tracing import infer_modswitch_by_num_levels, infer_optional_modswitch
from lattica_build.serialization.hom_op_pb2 import HomOpType


def is_uniform_quartic(coefs) -> bool:
    """Whether Chebyshev coefficients [..., degree + 1] are of degree 4 with the same positive T_4 coefficient in every
    polynomial."""
    return coefs.shape[-1] == 5 and bool(coefs[..., 4].min() > 0) and bool(coefs[..., 4].min() == coefs[..., 4].max())


def infer_elementwise(hom_params, input: HomValue, coefs, rows_budget, target_output_scale=None) -> HomValue:
    """The level and scale of HomPolyEvalElementwise's output, for Chebyshev coefficients [..., degree + 1] on input.

    A uniform quartic (is_uniform_quartic), whose T_4 coefficient is c / 8 (c the x**4 coefficient), takes two levels:
    the output has the scale of two squarings, each rescaled, divided by c. Any other polynomial takes
    ceil(log2(degree + 1)) levels and keeps the input's scale.
    """
    if target_output_scale is not None or not is_uniform_quartic(coefs):
        return infer_modswitch_by_num_levels(hom_params, input, num_levels=math.ceil(math.log2(coefs.shape[-1])),
                                             rows_budget=rows_budget, target_output_scale=target_output_scale)
    for _ in range(2):
        input = infer_optional_modswitch(hom_params, input, True, rows_budget, op_scale_up=input.pt_scale)
    return input.make_copy(pt_scale=Decimal(input.pt_scale) / Decimal(float(8 * coefs[..., 4].max())))


class HomPolyEvalElementwise(HomPolyEvalBase):
    """A polynomial per element of the input: element i of the output is p_i(x_i).

    The Chebyshev coefficients are the op's data, set with `set_data`, of shape `dims`: the polynomials' shape, which
    broadcasts against the input's shape without changing it, then the degree + 1 coefficients, lowest degree first.
    Elements that share coefficients (a size-1 axis of `dims`) share the polynomial. All the polynomials have the
    same degree, and take the levels `infer_elementwise` gives.

    Args:
        dims: Shape of the coefficient tensor: the polynomials' shape, then degree + 1.
        left: Lower bound of the approximation interval.
        right: Upper bound of the approximation interval.
        tol: Numerical tolerance for interval-rescale decisions.
        rows_budget: Optional allowed modulus rows for internal modswitch.
        target_output_scale: Optional plaintext scale of the output: the coefficients
            are scaled so that the output lands on it.
    """

    OP_TYPE = HomOpType.PolyEvalElementwise

    def __init__(
        self,
        dims: TensorShape,
        left: float = -1,
        right: float = 1,
        tol: float = 1e-8,
        rows_budget: Sequence[int] | None = None,
        target_output_scale: int | None = None,
    ) -> None:
        super(HomPolyEvalBase, self).__init__()   # no coefs attribute: the coefficients are the op's data
        self.dims = tuple(dims)
        self._degree = self.dims[-1] - 1
        if self._degree < 1:
            raise ValueError(f"HomPolyEvalElementwise needs a degree of at least 1, got {self._degree}")
        self.left = left
        self.right = right
        self.tol = tol
        self.rows_budget = rows_budget
        self.target_output_scale = target_output_scale

    def infer_output_shape(self, input: HomValue, **kwargs) -> HomValue:
        shape = torch.broadcast_shapes(input.tensor_shape, self.dims[:-1])
        if shape != tuple(input.tensor_shape):
            raise ValueError(f"The polynomials' shape {self.dims[:-1]} must broadcast against the input's shape "
                             f"{tuple(input.tensor_shape)} without changing it")
        return input

    def _infer_polynomial(self, hom_params, input: HomValue) -> HomValue:
        return infer_elementwise(hom_params, input, self._require_clear_data(), self.rows_budget, self.target_output_scale)

    def forward_clear(self, input):
        return self._clenshaw(input, self._require_clear_data().to(device=input.device, dtype=input.dtype))
