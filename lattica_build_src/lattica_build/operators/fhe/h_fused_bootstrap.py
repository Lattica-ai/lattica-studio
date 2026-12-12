"""See `operators/fhe/README.md` for usage details."""

import math

import torch

from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs
from lattica_build.operators.ml.h_nj_conv import NjLayout, bit_reverse_slices, on_batch_axes
from lattica_build.operators.polynomials.h_poly_eval_elementwise import HomPolyEvalElementwise, infer_elementwise
from lattica_build.params.level_and_scale_tracing import infer_modswitch_by_num_levels
from lattica_build.serialization.hom_op_pb2 import HomOpType


@on_batch_axes
class HomFusedBootstrap(HomFusedSlotsToCoefs):
    """A bootstrap of a coefficient-encoded map, with an activation and the next linear layers inside: complex for a
    padded map, of the real parts for a dense one.

    ModRaise, CoefsToSlots and EvalMod put the map's values in slots. EvalMod returns s = D sin(2 pi m / D) / (2 pi) for
    a value m, D = 2**log_delta, and the activation evaluates a Chebyshev series per channel on
    t = s / activation_bound, so its coefficients must take the inverse sine. Then HomFusedSlotsToCoefs's S1 and tails
    run on the activation's output (in S1 order) and give the tails' maps coefficient-encoded. Without tails the op
    returns the activation's values instead, all the map's in S1 order: as one value when they fit the ring's slots,
    and for a padded map that fills them twice as its x and y parts (the layout's slots_shape).

    Input: a coefficient-encoded map in NjLayout(in_channels, in_phases, dense), as HomFusedSlotsToCoefs outputs it:
    (n_slots,) for a padded map's 2 n_slots values or a dense map's n_slots. data: the activation
    [in_channels, degree + 1], lowest degree first, then the tails' tensors as HomFusedSlotsToCoefs takes them.
    Output: as HomFusedSlotsToCoefs's.
    Levels: after EvalMod the ciphertext holds the StC rows, the pipeline's and the base word; the activation's levels,
    then (with tails) one per S1 level and one for the tails come from those rows in order. EvalMod ends at the scale
    of the activation's first prime. The output has the activation's scale (infer_elementwise) unless
    target_output_scale sets it.

    Args:
        in_channels, in_phases, dense: The input map's NjLayout.
        tails, padded_tails: The tails, as HomFusedSlotsToCoefs's; [] for the activation's values.
        s1_levels: S1's stage counts per level, as HomFusedSlotsToCoefs's.
        activation_bound: The bound on |s| that t = s / activation_bound keeps in [-1, 1].
        log_delta: The chain's log_delta for the input's slot count: the bootstrap's headroom q0 / |m| in bits.
        target_output_scale: The output's scale; None keeps the activation's.
    """

    OP_TYPE = HomOpType.FusedBootstrap

    def __init__(self, in_channels: int, in_phases: int, tails: list[dict], s1_levels, activation_bound: float,
                 log_delta: int, target_output_scale: int | None = None, dense: bool = False,
                 padded_tails: bool = False) -> None:
        super(HomFusedSlotsToCoefs, self).__init__()   # no input_order: the input is coefficient-encoded
        if padded_tails and not dense:
            raise ValueError("padded_tails takes a dense input")
        self.in_channels = in_channels
        self.in_phases = in_phases
        self.dense = dense
        self.padded_tails = padded_tails
        self.tails = tails
        self.s1_levels = tuple(s1_levels)
        self.activation_bound = activation_bound
        self.log_delta = log_delta
        self.target_output_scale = target_output_scale

    def own_axes(self):
        return 1

    def infer_output_shape(self, input: HomValue, internal_n=None, **kwargs) -> HomValue:
        layout = NjLayout(self.in_channels, self.in_phases, self.dense)
        size = layout.size
        if input.tensor_shape != layout.slots_shape[-1:]:
            raise ValueError(f"HomFusedBootstrap takes the {size} values of its input map coefficient-encoded, as "
                             f"{layout.slots_shape[-1:]}; got {input.tensor_shape}")
        if self.padded_tails and size != internal_n:
            raise ValueError(f"padded_tails takes a map that fills the ring's {internal_n} slots; this one has {size} "
                             f"values")
        if self.tails:
            return self._tails_output(input)
        if size <= internal_n:
            return input.make_copy(tensor_shape=(size,), n_axis=0, n_slots=size)
        if self.dense or size != 2 * internal_n:
            raise ValueError(f"the activation's {size} values must fit the ring's {internal_n} slots, or fill them "
                             f"twice as a padded map's two parts")
        return input.make_copy(tensor_shape=layout.slots_shape, n_axis=1, n_slots=internal_n)

    def infer_output_level_and_scale(self, input: HomValue, hom_params=None, **kwargs) -> HomValue:
        mod_chain = hom_params.mod_chain
        rows = [row for name in ("boot_stc", "pipeline", "boot_base") for row in mod_chain.section_rows[name]]
        output = input.make_copy(active_rows=mod_chain.full_active_rows[rows].tolist(),
                                 active_cols=mod_chain.full_active_cols[rows].tolist(),
                                 pt_scale=mod_chain.factors_per_row[rows[0]][0])
        output = infer_elementwise(hom_params, output, self._data()[0], rows_budget=None)
        if self.tails:
            output = infer_modswitch_by_num_levels(hom_params, output, num_levels=len(self.s1_levels) + 1,
                                                   rows_budget=None)
        return output if self.target_output_scale is None else output.make_copy(pt_scale=self.target_output_scale)

    def forward_clear(self, input):
        activation, *tails_data = self._data()
        layout = NjLayout(self.in_channels, self.in_phases, self.dense)
        d = 2.0 ** self.log_delta
        values = input.real if self.dense else torch.cat((input.real, input.imag))
        s = d * torch.sin(2 * math.pi * values / d) / (2 * math.pi)
        polynomials = HomPolyEvalElementwise(dims=(self.in_channels, 1, 1, activation.shape[-1])).set_data(activation)
        x = polynomials.forward_clear(layout.unpack(s) / self.activation_bound)
        if not self.tails:
            values = bit_reverse_slices(layout.pack(x))
            # outside a traced pipeline there is no ring size, and the values stay one value
            internal_n = self._clear_option("internal_n", layout.size)
            return values if layout.size <= internal_n else values.reshape(layout.slots_shape)
        return self._apply_tails(x, tails_data)
