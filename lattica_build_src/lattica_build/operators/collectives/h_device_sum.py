"""Sums over devices in deployment order, independent of the tensor axes."""

import torch

from lattica_build.operators.collectives.abstract import HomCollective
from lattica_build.serialization.hom_op_pb2 import HomOpType


class HomDeviceExclusiveSum(HomCollective):
    """Each device receives the sum of all preceding devices, starting with zero."""

    OP_TYPE = HomOpType.DeviceExclusiveSum

    @staticmethod
    def across_devices(inputs):
        prefix = torch.zeros_like(inputs[0])
        outputs = [prefix]
        for value in inputs[:-1]:
            prefix = prefix + value
            outputs.append(prefix)
        return outputs


class HomDeviceSum(HomCollective):
    """Sum the active devices and continue only on the first device."""

    OP_TYPE = HomOpType.DeviceSum

    @staticmethod
    def across_devices(inputs):
        return [sum(inputs[1:], inputs[0])]
