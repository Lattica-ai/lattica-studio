"""See `operators/ml/README.md` for usage details."""

from typing import Union

import torch

from lattica_build.base_classes.hom_value import TensorShape
from lattica_build.operators.arithmetic.h_const_add import HomConstAdd
from lattica_build.operators.arithmetic.h_const_mul import HomConstMul
from lattica_build.operators.composite.sequential import SequentialHomOp


class HomBatchNorm(SequentialHomOp):
    """BatchNorm as a composite `const_mul` + `const_add` graph.

    The op converts BatchNorm parameters into affine constants:
    `scale = gamma / sqrt(var + eps)` and `bias = beta - mean * scale`.

    Args:
        dims: Shape the per-channel constants are stored in, broadcast with the
            input: `(C, 1)` for an input of shape `[C, H * W]`.
        target_output_scale: Optional plaintext scale of the output: `scale` is
            scaled up so that the output lands on it.
    """

    def __init__(self, dims: TensorShape, target_output_scale: int | None = None) -> None:
        self.h_scale = HomConstMul(dims, target_output_scale=target_output_scale)
        self.h_bias = HomConstAdd(dims)

        super().__init__(self.h_scale, self.h_bias)

    def set_data(
        self,
        mean: torch.Tensor,
        var: torch.Tensor,
        gamma: Union[torch.Tensor, None],
        beta: Union[torch.Tensor, None],
        eps: float = 1e-5,
    ) -> "HomBatchNorm":
        """Set BatchNorm statistics and derive affine constants.

        `gamma`/`beta` default to ones/zeros when omitted. The constants are
        stored in the shape `dims`.

        Args:
            mean: BatchNorm running mean shaped `[C]`.
            var: BatchNorm running variance shaped `[C]`.
            gamma: BatchNorm scale parameter shaped `[C]` (or `None`).
            beta: BatchNorm shift parameter shaped `[C]` (or `None`).
            eps: Epsilon added for numerical stability.
        """
        if mean is None or var is None:
            raise ValueError("Mean and variance must be provided")

        if gamma is None:
            gamma = torch.ones(mean.shape)

        if beta is None:
            beta = torch.zeros(mean.shape)

        scale = gamma / (var + eps) ** 0.5
        bias = beta - mean * scale
        self.h_scale.set_data(scale.reshape(self.h_scale.dims))
        self.h_bias.set_data(bias.reshape(self.h_bias.dims))
        return self
