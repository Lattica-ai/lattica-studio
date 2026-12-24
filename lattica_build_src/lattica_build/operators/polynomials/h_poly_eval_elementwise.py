"""See `operators/polynomials/README.md` for usage details."""

from typing import Sequence

import torch

from lattica_build.base_classes.hom_value import HomValue, TensorShape
from lattica_build.operators.polynomials.h_poly_eval_base import HomPolyEvalBase
from lattica_build.serialization.hom_op_pb2 import HomOpType


class HomPolyEvalElementwise(HomPolyEvalBase):
    """A polynomial per element of the input: element i of the output is p_i(x_i).

    The Chebyshev coefficients are the op's data, set with `set_data`, of shape `dims`: the polynomials' shape, which
    broadcasts against the input's shape without changing it, then the degree + 1 coefficients, lowest degree first.
    Elements that share coefficients (a size-1 axis of `dims`) share the polynomial. All the polynomials have the
    same degree, so they take the same levels as one polynomial of that degree (`HomPolyEvalBase`).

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

    def forward_clear(self, input):
        return self._clenshaw(input, self._require_clear_data().to(device=input.device, dtype=input.dtype))
