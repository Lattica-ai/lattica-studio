"""See `operators/polynomials/README.md` for usage details."""

from typing import Sequence

import torch

from lattica_build.base_classes.hom_value import HomValue, TensorShape
from lattica_build.operators.polynomials.h_poly_eval_base import HomPolyEvalCommon
from lattica_build.serialization.hom_op_pb2 import HomOpType


class HomPolyEvalElementwise(HomPolyEvalCommon):
    """A polynomial per element of the input: element i of the output is p_i(x_i).

    The Chebyshev coefficients are the op's data, set with `set_data`, of shape `dims`: the polynomials' shape, then the
    degree + 1 coefficients, lowest degree first. The polynomials' shape is laid over the input's shape from the right,
    as in broadcasting: each of its axes has the input's size, for a polynomial per index, or 1, for one polynomial
    along the axis, and missing leading axes count as 1. For an input of shape (3, 6), (3, 6) is a polynomial per
    element, (3, 1) one per row, and (6,) or (1, 6) one per column.

    The coefficients are data, unlike `HomPolyEvalBase`'s, because there can be as many polynomials as elements. All
    the polynomials have the same degree, so they take the levels of one polynomial of that degree. Building a pipeline
    before `set_data` fails.

    Args:
        dims: Shape of the coefficient tensor: the polynomials' shape, then degree + 1.
        left: Lower bound of the approximation interval.
        right: Upper bound of the approximation interval.
        tol: Numerical tolerance for interval-rescale decisions.
        rows_budget: Optional allowed modulus rows for internal modswitch.
    """

    OP_TYPE = HomOpType.PolyEvalElementwise

    def __init__(
        self,
        dims: TensorShape,
        left: float = -1,
        right: float = 1,
        tol: float = 1e-8,
        rows_budget: Sequence[int] | None = None,
    ) -> None:
        super().__init__(tuple(dims)[-1] - 1, left=left, right=right, tol=tol, rows_budget=rows_budget)
        self.dims = tuple(dims)
        if self._degree < 1:
            raise ValueError(f"HomPolyEvalElementwise needs a degree of at least 1, got {self._degree}")

    def infer_output_shape(self, input: HomValue, **kwargs) -> HomValue:
        shape = torch.broadcast_shapes(input.tensor_shape, self.dims[:-1])
        if shape != tuple(input.tensor_shape):
            raise ValueError(f"The polynomials' shape {self.dims[:-1]} must broadcast against the input's shape "
                             f"{tuple(input.tensor_shape)} without changing it")
        return input

    def infer_output_level_and_scale(self, input: HomValue, hom_params=None, **kwargs) -> HomValue:
        if self.data is None:
            raise ValueError("HomPolyEvalElementwise has no coefficients: set them with set_data before building")
        return super().infer_output_level_and_scale(input, hom_params=hom_params, **kwargs)

    def forward_clear(self, input):
        return self._clenshaw(input, self._require_clear_data().to(device=input.device, dtype=input.dtype))
