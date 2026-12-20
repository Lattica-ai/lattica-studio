"""See `operators/fhe/README.md` for usage details."""

import math

import torch

from lattica_build.base_classes.hom_value import HomValue
from lattica_build.operators.fhe.h_fused_slots_to_coefs import HomFusedSlotsToCoefs
from lattica_build.operators.ml.h_nj_conv import NjLayout, bit_reverse_slices, on_batch_axes
from lattica_build.operators.polynomials.h_poly_eval_elementwise import (HomPolyEvalElementwise, infer_elementwise,
                                                                        is_uniform_quartic)
from lattica_build.params.level_and_scale_tracing import infer_modswitch_by_num_levels
from lattica_build.serialization.hom_op_pb2 import HomOpType


@on_batch_axes
class HomFusedBootstrap(HomFusedSlotsToCoefs):
    """A bootstrap of a coefficient-encoded map, with an activation and the next linear layers inside: complex for a
    padded map, of the real parts for a dense one. It needs a complex input and slim_boot=False.

    ModRaise, CoefsToSlots and EvalMod put the map's values in slots. EvalMod returns s = D sin(2 pi m / D) / (2 pi) for
    a value m, D = 2**log_delta, and the activation evaluates a Chebyshev series per channel on
    t = s / activation_bound, so its coefficients must take the inverse sine. Then HomFusedSlotsToCoefs's S1 and tails
    run on the activation's output (in S1 order) and give the tails' maps coefficient-encoded. Without tails the op
    returns the activation's values instead, all the map's in S1 order as one value, which must fit the ring's slots.
    In the clear they are zero off the image positions; the ciphertext holds other values there.
    With pairs, the input holds two dense maps, x + i y, as a HomFusedSlotsToCoefs with guard_free outputs them: the
    real parts are x's values and the imaginary parts y's. CoefsToSlots returns the two parts, the activation and the
    tails run on each map alone, and the output holds x's and then y's on a new first axis.

    Input: a coefficient-encoded map in NjLayout at `phases` phases, as HomFusedSlotsToCoefs outputs it: (n_slots,)
    for a padded map's 2 n_slots values or a dense map's n_slots. data: the activation [channels, degree + 1], one
    series per channel, lowest degree first, for the map's first channels (the others get the zero series), then the
    tails' tensors as HomFusedSlotsToCoefs takes them. Output: as HomFusedSlotsToCoefs's.
    Levels: after EvalMod the ciphertext holds the StC rows, the pipeline's and the base word; the activation's levels,
    then (with tails) one per S1 level and one for the tails come from those rows in order. With fewer levels than the
    chain has StC primes, the ciphertext holds only the last StC primes, as many as the levels. EvalMod ends at the
    scale of the activation's first prime. Without tails the output has the activation's scale (infer_elementwise);
    with tails it is target_output_scale.

    Args:
        tails: The tails, as HomFusedSlotsToCoefs's; [] for the activation's values.
        s1_levels: S1's stage counts per level, as HomFusedSlotsToCoefs's.
        activation_bound: The bound on |s| that t = s / activation_bound keeps in [-1, 1].
        log_delta: The chain's log_delta for the input's slot count: the bootstrap's headroom q0 / |m| in bits.
        phases: The input map's phases.
        target_output_scale: The tails' output scale: required with tails, None without.
        pad: The layouts' pad (NjLayout).
        dense, padded_tails: As HomFusedSlotsToCoefs's.
        levels_after: The levels the graph uses on the output before the next bootstrap. The bootstrap keeps them:
            its output holds that many primes more than q0.
        short_cosine: Use a degree-12 cosine and four double angles for the low-precision profile.
            This changes the approximation error, with the same eight levels. The default keeps the profile's fit.
        pairs: The input holds two dense maps, x + i y, that fill the ring's slots, as above.
    """

    OP_TYPE = HomOpType.FusedBootstrap

    def __init__(self, tails: list[dict], s1_levels, activation_bound: float, log_delta: int, phases: int,
                 target_output_scale: int | None = None, pad: int = 1, dense: bool = False,
                 padded_tails: bool = False, levels_after: int = 0, pairs: bool = False,
                 short_cosine: bool = False) -> None:
        # EvalMod leaves the values in S1 order
        super().__init__(tails, s1_levels, "s1", target_output_scale, phases, pad, dense, padded_tails)
        if bool(tails) != (target_output_scale is not None):
            raise ValueError("HomFusedBootstrap takes a target_output_scale with tails and none without")
        if pairs and not dense:
            raise ValueError("pairs takes two maps in the dense layout")
        self.pairs = pairs
        # Omit the optional field from existing serialized graphs.
        self.short_cosine = True if short_cosine else None
        self.activation_bound = activation_bound
        self.log_delta = log_delta
        self.levels_after = levels_after

    def own_axes(self):
        return 1

    def infer_output_is_complex(self, input: HomValue) -> bool:
        # the tails' maps are coefficient-encoded; the activation's values are real
        return bool(self.tails)

    def infer_output_shape(self, input: HomValue, internal_n: int, **kwargs) -> HomValue:
        if not input.is_complex:
            raise ValueError("HomFusedBootstrap takes a complex input, a coefficient-encoded map")
        if len(input.tensor_shape) != 1:
            raise ValueError(f"HomFusedBootstrap takes its input map coefficient-encoded, as (n_slots,); got "
                             f"{input.tensor_shape}")
        activation, *tails_data = self._data()
        size = input.tensor_shape[0] * (1 if self.dense else 2)
        layout = NjLayout.of_size(size, self.phases, self.pad, self.dense)
        if activation.shape[0] > layout.channels:
            raise ValueError(f"the activation has {activation.shape[0]} channels; the map holds {layout.channels} at "
                             f"{layout.phases} phases")
        if self.pairs and size != internal_n:
            raise ValueError(f"pairs takes maps that fill the ring's {internal_n} slots; these have {size} values")
        if self.tails:
            output = self._tails_output(input, layout, tails_data, internal_n)
        elif size > internal_n:
            raise ValueError(f"the activation's {size} values must fit the ring's {internal_n} slots")
        else:
            output = input.make_copy(tensor_shape=(size,), n_axis=0, n_slots=size)
        if not self.pairs:
            return output
        return output.make_copy(tensor_shape=(2, *output.tensor_shape), n_axis=len(output.tensor_shape))

    def levels_after_eval_mod(self) -> int:
        """The levels after EvalMod up to the next bootstrap: the activation's, with tails one per S1 level and one for
        the tails, and levels_after."""
        activation = self._data()[0]
        activation_levels = 2 if is_uniform_quartic(activation) else math.ceil(math.log2(activation.shape[-1]))
        return activation_levels + (len(self.s1_levels) + 1 if self.tails else 0) + self.levels_after

    def infer_output_level_and_scale(self, input: HomValue, hom_params=None, **kwargs) -> HomValue:
        if hom_params.slim_boot:
            raise ValueError("HomFusedBootstrap needs slim_boot=False")
        mod_chain = hom_params.mod_chain
        activation = self._data()[0]
        tail_levels = len(self.s1_levels) + 1 if self.tails else 0
        num_levels = self.levels_after_eval_mod()
        stc_rows = mod_chain.section_rows["boot_stc"]
        rows = stc_rows + mod_chain.section_rows["pipeline"] + mod_chain.section_rows["boot_base"]
        cols = mod_chain.full_active_cols[rows].tolist()
        # A bootstrap with fewer levels than the chain has StC primes leaves the first StC primes out, so its last
        # level drops the last StC prime. EvalMod ends at the scale of the first StC prime that the ciphertext holds.
        stc_primes = [(i, col) for i in range(len(stc_rows)) for col, on in enumerate(cols[i]) if on]
        left_out = max(0, len(stc_primes) - num_levels)
        for i, col in stc_primes[:left_out]:
            cols[i][col] = 0
        held = [i for i in range(len(rows)) if any(cols[i])]
        first_row, first_col = stc_primes[left_out]
        output = input.make_copy(active_rows=[rows[i] for i in held], active_cols=[cols[i] for i in held],
                                 pt_scale=mod_chain.factors_per_row[rows[first_row]][first_col])
        output = infer_elementwise(hom_params, output, activation, rows_budget=None)
        output = infer_modswitch_by_num_levels(hom_params, output, num_levels=tail_levels, rows_budget=None)
        return output if self.target_output_scale is None else output.make_copy(pt_scale=self.target_output_scale)

    def forward_clear(self, input):
        activation, *tails_data = self._data()
        if self.pairs:
            maps = (input.real, input.imag)
        else:
            maps = (input.real if self.dense else torch.cat((input.real, input.imag)),)
        layout = NjLayout.of_size(maps[0].shape[-1], self.phases, self.pad, self.dense)
        # the map's channels beyond the activation's get the zero series
        activation = torch.nn.functional.pad(activation, (0, 0, 0, layout.channels - activation.shape[0]))
        d = 2.0 ** self.log_delta
        polynomials = HomPolyEvalElementwise(dims=(layout.channels, 1, 1, activation.shape[1])).set_data(activation)
        outputs = []
        for values in maps:
            s = d * torch.sin(2 * math.pi * values / d) / (2 * math.pi)
            x = polynomials.forward_clear(layout.unpack(s) / self.activation_bound)
            outputs.append(self._apply_tails(x, layout, tails_data) if self.tails
                           else bit_reverse_slices(layout.pack(x), layout.slice_size))
        return torch.stack(outputs) if self.pairs else outputs[0]
