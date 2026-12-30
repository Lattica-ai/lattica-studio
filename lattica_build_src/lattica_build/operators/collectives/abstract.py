from lattica_build.base_classes.hom_op import HomOp


class HomCollective(HomOp):
    """A leaf that consumes one input per active device in deployment order."""

    def forward_clear(self, input):
        return self.across_devices([input])[0]

    @staticmethod
    def across_devices(inputs):
        """Return one result for each device that continues the pipeline."""
        raise NotImplementedError
