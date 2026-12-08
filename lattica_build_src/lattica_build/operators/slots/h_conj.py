"""See `operators/slots/README.md` for usage details."""

import torch

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.serialization.hom_op_pb2 import HomOpType


class HomConj(HomOp):
    """Complex conjugation of every slot."""

    OP_TYPE = HomOpType.Conj

    def forward_clear(self, input):
        return torch.conj_physical(input)


class HomAddConj(HomOp):
    """Add each slot to its conjugate, yielding twice its real part at the input scale."""

    OP_TYPE = HomOpType.AddConj

    def infer_output_is_complex(self, input) -> bool:
        return False

    def forward_clear(self, input):
        return 2 * input.real
