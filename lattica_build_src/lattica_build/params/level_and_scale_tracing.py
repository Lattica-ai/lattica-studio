"""See `params/README.md` for usage details."""

import copy
import math
import warnings

import torch

from lattica_build.base_classes.hom_value import HomValue
from typing import Sequence, Tuple
from decimal import Decimal

from lattica_build.params.primes_utils import get_primes_from_precisions_list


# A target_output_scale that puts each constant of an op more than this many bits below its scale without a target
# draws a warning: the constant's rounding error grows by the same factor.
MAX_TARGET_PRECISION_LOSS_BITS = 10


class ModulusChain():

    def __init__(self, hom_params):
        self._set_pipeline_sections(hom_params)
        self.post_init()
        # the absolute rows the level tracing drops, in order (apply_drop_config)
        self.drop_order = []

    def _set_pipeline_sections(self, hom_params):
        boot_params = hom_params.boot_params
        before, after = ([], []) if boot_params is None else boot_params.chain_sections()
        self.mod_chain_sections = before + [("pipeline", hom_params.full_q_list_precision)] + after
        self.mod_chain_sections.append(
            ["special_primes", ((61,),) * hom_params.num_special_primes],
        )

    def post_init(self):
        # Compute rows range for each section.
        self.section_rows = {}
        current_row = 0
        for section_name, section_q_list in self.mod_chain_sections:
            num_rows = len(section_q_list)
            self.section_rows[section_name] = list(range(current_row, current_row + num_rows))
            current_row += num_rows

        # Compute full q_list
        self.full_q_list = []
        for _, section_q_list in self.mod_chain_sections:
            self.full_q_list.extend(section_q_list)

        # Compute full active rows and active cols
        num_cols_per_row = torch.tensor([len(row) for row in self.full_q_list])
        self.max_num_cols = num_cols_per_row.max().item()
        self.num_rows = len(self.full_q_list)
        self.full_active_rows = torch.arange(0, self.num_rows)
        self.full_active_cols = torch.zeros(size=(self.num_rows, self.max_num_cols), dtype=torch.int32)
        for row_idx, num_cols in enumerate(num_cols_per_row):
            self.full_active_cols[row_idx, :num_cols] = 1

        # Sample primes, boot_base first, so q0 is the same prime the one-row
        # ring-switch subring chain gets.
        base_rows = self.section_rows.get("boot_base", [])
        order = base_rows + [row for row in range(self.num_rows) if row not in base_rows]
        drawn = dict(zip(order, get_primes_from_precisions_list([self.full_q_list[row] for row in order])))
        self.factors_per_row = [drawn[row] for row in range(self.num_rows)]

    def get_rows_of_sections(self, section_names):
        rows = []
        for section_name in section_names:
            rows += self.section_rows[section_name]
        return rows

    def get_all_rows(self):
        sections = list(self.section_rows.keys())
        return self.get_rows_of_sections(sections)

    def traced_consumption_order(self):
        """Pipeline rows ordered by their last drop, then the rows never dropped (HomParams.consumption_order)."""
        pipeline = self.section_rows["pipeline"]
        dropped = list(dict.fromkeys(row for row in reversed(self.drop_order) if row in pipeline))[::-1]
        return tuple(dropped + [row for row in pipeline if row not in dropped])

    def get_init_rows(self, params):
        active_rows = copy.deepcopy(self.section_rows["pipeline"])
        if not params.bootstrapping:
            return active_rows

        if params.num_init_rows is not None:
            # num_init_rows counts from the bottom of the chain: the last pipeline rows
            active_rows = active_rows[len(active_rows) - params.num_init_rows:]
        if params.boot_params.slim_boot:
            active_rows += self.section_rows["boot_stc"]
        active_rows += self.section_rows["boot_base"]
        return active_rows


def init_active_rows_cols(hom_params):
    """Initialize the active rows and cols for a fresh ciphertext."""
    mod_chain = hom_params.mod_chain
    rows = mod_chain.get_init_rows(hom_params)
    return (
        mod_chain.full_active_rows[rows].tolist(),
        mod_chain.full_active_cols[rows].tolist()
    )

def _get_drop_row_config(mod_chain, active_rows, relative_row_idx, active_cols_in_chosen_row, **kwargs):
    factors_of_active_rows = [row_factors for i, row_factors in enumerate(mod_chain.factors_per_row) if i in active_rows]
    factors_of_chosen_row = factors_of_active_rows[relative_row_idx]
    scale_down_by = torch.tensor(
        [p for i, p in enumerate(factors_of_chosen_row) if active_cols_in_chosen_row[i] == 1],
        dtype=torch.int64
    ).prod().item()
    return [relative_row_idx, None, scale_down_by]

def _get_drop_cols_config(mod_chain, active_rows, relative_row_idx, cols_to_drop):
    factors_of_active_rows = [row_factors for i, row_factors in enumerate(mod_chain.factors_per_row) if i in active_rows]
    factors_of_chosen_row = factors_of_active_rows[relative_row_idx]
    scale_down_by = torch.tensor(factors_of_chosen_row, dtype=torch.int64)[cols_to_drop].prod().item()
    return [relative_row_idx, cols_to_drop, scale_down_by]

def _get_drop_config_for_x_levels_in_a_given_row(
        mod_chain, active_rows, active_cols, relative_row_idx, num_cols_to_drop
):
    active_cols_in_chosen_row = active_cols[relative_row_idx]
    if sum(active_cols_in_chosen_row) == num_cols_to_drop:
        # Drop all row
        return _get_drop_row_config(mod_chain, active_rows, relative_row_idx, active_cols_in_chosen_row)
    else:
        # Drop some cols
        cols_to_drop = []
        for col_idx, is_active in enumerate(active_cols_in_chosen_row):
            if is_active:
                cols_to_drop.append(col_idx)
            if len(cols_to_drop) == num_cols_to_drop:
                break
        return _get_drop_cols_config(mod_chain, active_rows, relative_row_idx, cols_to_drop)

def _get_config_for_row_or_col(mod_chain, active_rows, active_cols, rows_budget: Sequence[int] | None):
    """Choose the first available col to drop from the rows_budget."""
    for relative_row_idx, abs_row_idx in enumerate(active_rows):
        if rows_budget is not None and abs_row_idx not in rows_budget:
            continue
        return _get_drop_config_for_x_levels_in_a_given_row(
            mod_chain, active_rows, active_cols, relative_row_idx, 1
        )
    raise ValueError(f"Trying to drop level but no valid level found."
                     f" {active_rows=}, {active_cols=}, {rows_budget=}")


def apply_drop_config(
        mod_chain: 'ModulusChain',
        input: HomValue,
        drop_config: Tuple[int, Sequence[int] | None, int],
):
    relative_row, cols_to_drop, scale_down_by = drop_config
    mod_chain.drop_order.append(int(input.active_rows[relative_row]))
    if cols_to_drop is None:
        # Drop the whole row.
        new_cols = input.active_cols[:relative_row] + input.active_cols[relative_row + 1:]
        new_rows = input.active_rows[:relative_row] + input.active_rows[relative_row + 1:]
    else:
        # Drop cols_to_drop columns from the row at relative_row.
        new_cols = copy.deepcopy(input.active_cols)
        for col in cols_to_drop:
            new_cols[relative_row][col] = 0
        new_rows = input.active_rows

    new_scale = Decimal(input.pt_scale) / Decimal(scale_down_by)

    return input.make_copy(
        active_rows=new_rows,
        active_cols=new_cols,
        pt_scale=new_scale,
    )

def infer_optional_modswitch(hom_params: 'HomParams', input: HomValue, with_modswitch: bool, rows_budget: Sequence[int], op_scale_up: int | None, target_output_scale: int | None = None, constants_sharing_target: int = 1) -> HomValue:
    """Optionally drop a single row/col based on an optional with_modswitch flag.

    if op_scale_up is None:
        if with_modswitch=True, scale-up by the same prime we later scale-down by (so overall scale remains the same).
        if with_modswitch=False, scale-up by the default pt_scale.
    if op_scale_up is a number, scale-up by that number.
    if target_output_scale is a number, the op scales up by the factor that brings the output's pt_scale to
    target_output_scale across the mod switch, which it needs, so op_scale_up must be None. The op spreads that
    factor over constants_sharing_target constants, each one taking its constants_sharing_target-th root, and a
    warning is issued when that puts them more than MAX_TARGET_PRECISION_LOSS_BITS bits below their scale without
    a target.

    """
    return infer_optional_modswitch_and_scale_up(
        hom_params, input, with_modswitch, rows_budget, op_scale_up, target_output_scale, constants_sharing_target)[0]


def infer_optional_modswitch_and_scale_up(hom_params: 'HomParams', input: HomValue, with_modswitch: bool, rows_budget: Sequence[int], op_scale_up: int | None, target_output_scale: int | None = None, constants_sharing_target: int = 1) -> Tuple[HomValue, int | Decimal]:
    """infer_optional_modswitch, and the scale-up of the op's constants."""
    if target_output_scale is not None and not with_modswitch:
        raise ValueError(f"target_output_scale={target_output_scale} needs with_modswitch=True: without a mod switch "
                         f"a target only sets the constant's scale, which pt_scale does.")
    if op_scale_up is not None and target_output_scale is not None:
        raise ValueError(f"Got both a scale-up for the op's constant ({op_scale_up}) and "
                         f"target_output_scale={target_output_scale}: each one sets the constant's scale, give one.")
    if not with_modswitch:
        if op_scale_up is None:
            op_scale_up = hom_params.pt_scale
        res = input.make_copy(pt_scale=input.pt_scale * op_scale_up)
    else:
        drop_config = _get_config_for_row_or_col(
            hom_params.mod_chain, input.active_rows, input.active_cols, rows_budget=rows_budget
        )
        if op_scale_up is None:
            op_scale_up = drop_config[2]
        res = input.make_copy(pt_scale=input.pt_scale * op_scale_up)
        res = apply_drop_config(hom_params.mod_chain, res, drop_config)

    if target_output_scale is None:
        return res, op_scale_up
    _warn_on_target_precision_loss(target_output_scale, input.pt_scale, constants_sharing_target)
    scale_up = Decimal(target_output_scale) * drop_config[2] / Decimal(input.pt_scale)
    # a Decimal: an int above 2^53 is rounded when the trace is written
    return res.make_copy(pt_scale=Decimal(target_output_scale)), scale_up


def _warn_on_target_precision_loss(target_output_scale, input_scale, constants_sharing_target):
    """Warn when target_output_scale puts each of the op's constants more than MAX_TARGET_PRECISION_LOSS_BITS bits
    below its scale without a target. That factor is (input scale / target)^(1 / constants_sharing_target): the
    dropped primes and the constants' size and packing are the same with and without a target."""
    loss_bits = math.log2(Decimal(input_scale) / Decimal(target_output_scale)) / constants_sharing_target
    if loss_bits > MAX_TARGET_PRECISION_LOSS_BITS:
        smallest_target = math.ceil(Decimal(input_scale) / 2 ** (MAX_TARGET_PRECISION_LOSS_BITS * constants_sharing_target))
        warnings.warn(
            f"target_output_scale={target_output_scale} puts each of the op's constants {loss_bits:.1f} bits below "
            f"its scale without a target, so their rounding error grows that much. A target_output_scale of at least "
            f"{smallest_target} costs at most {MAX_TARGET_PRECISION_LOSS_BITS} bits.")


def infer_constant_mul_modswitch(op, hom_params: 'HomParams', input: HomValue, with_modswitch: bool, rows_budget: Sequence[int] | None = None, constants_sharing_target: int = 1) -> HomValue:
    """infer_optional_modswitch for an op whose constants are scaled up by op.pt_scale, or by the factor that
    op.target_output_scale sets. With a target, op.pt_scale becomes that factor: the backend multiplies by it.
    Without one, op.pt_scale needs with_modswitch=False: with a mod switch the output would land at
    input scale * pt_scale / the dropped prime, which the build picks."""
    target_output_scale = op.target_output_scale
    if target_output_scale is None and op.pt_scale is not None and with_modswitch:
        raise ValueError(f"pt_scale={op.pt_scale} needs with_modswitch=False: with a mod switch, set the output's "
                         f"scale with target_output_scale.")
    output, scale_up = infer_optional_modswitch_and_scale_up(
        hom_params, input, with_modswitch, rows_budget,
        # with a target, op.pt_scale holds the factor an earlier trace resolved
        op_scale_up=None if target_output_scale is not None else op.pt_scale,
        target_output_scale=target_output_scale, constants_sharing_target=constants_sharing_target)
    if target_output_scale is not None:
        op.pt_scale = scale_up
    return output

def infer_modswitch_by_num_levels(hom_params: 'HomParams', input: HomValue, num_levels: int, rows_budget: Sequence[int], target_output_scale: int | None = None, constants_sharing_target: int = 1) -> HomValue:
    """Drop multiple rows/cols according to the `num_levels` param. If target_output_scale is a number, the
    output's pt_scale is it, which needs num_levels >= 1. constants_sharing_target is the number of the op's constants
    the target's factor is spread over: the stages of all the levels of an expand or a running sum, the
    coefficients of a polynomial at once."""
    if target_output_scale is not None and num_levels < 1:
        raise ValueError(f"target_output_scale={target_output_scale} was given, but the op consumes no level here: "
                         f"it multiplies by no constant whose scale could set the output's.")
    for level in range(num_levels):
        input = infer_optional_modswitch(
            hom_params, input, True, rows_budget, op_scale_up=None,
            target_output_scale=target_output_scale if level == num_levels - 1 else None,
            constants_sharing_target=constants_sharing_target,
        )
    return input

def _get_relative_new_indices(active_rows, target_rows):
    """ Get the relative indices in active_rows for each target_row."""
    # Compare every target against active_rows (broadcasts to [m, n])
    matches = torch.tensor(target_rows)[:, None] == torch.tensor(active_rows)[None, :]
    # Get the index in active_rows for each target
    relative_new_indices = matches.int().argmax(dim=1)
    relative_new_indices.sort()
    return relative_new_indices

def _verify_rows_cols_are_subset(input_1, input_2):
    if not set(input_1.active_rows).issubset(set(input_2.active_rows)):
        return False
    active_cols_1 = torch.tensor(input_1.active_cols)
    rows_of_one_in_two = _get_relative_new_indices(input_2.active_rows, input_1.active_rows)
    active_cols_2 = torch.tensor(input_2.active_cols)[rows_of_one_in_two]
    return ((1 - active_cols_1) + (active_cols_1 * active_cols_2)).all()

def infer_adjust_levels_and_scale(shaped_output: HomValue, input_2: HomValue) -> HomValue:
    """Infer a compatible level/scale metadata state for binary ops.

    shaped_output is the op's shape-inference output (both inputs' shape and
    period, at the first input's rows/cols and scale), which the tracer passes
    in place of the first input. input_2 is the op's second input.

    The two are compatible if one's active rows/cols are a subset of the
    other's. The function then returns shaped_output at the subset-compatible
    (lower) one's rows/cols and scale.

    If neither is a subset of the other, a `ValueError` is raised.

    Operation-specific nuance:
        - Add/Sub path: if inputs are already at the same level (same rows/cols)
          then scales are expected to match; otherwise add/sub is invalid. When
          levels differ, callers first align to the lower level and can use that
          step to reconcile scale as needed.
        - Mul path: callers align to the lower level but keep multiplication
          scale policy separate.

    This helper performs the shared level-alignment subset check and returns the
    aligned metadata representative used by those caller policies.
    """
    one_sub_of_two = _verify_rows_cols_are_subset(shaped_output, input_2)
    two_sub_of_one = _verify_rows_cols_are_subset(input_2, shaped_output)

    if one_sub_of_two and two_sub_of_one:
        return shaped_output

    if not (one_sub_of_two or two_sub_of_one):
        raise ValueError(
            f'Cannot adjust levels of ciphertexts with different active rows and cols:'
            f'input_1.active_rows={shaped_output.active_rows!r} {input_2.active_rows=}'
            f'input_1.active_cols={shaped_output.active_cols!r} {input_2.active_cols=}. '
            f'One must be a subset of the other.')

    lower = shaped_output if one_sub_of_two else input_2

    return shaped_output.make_copy(active_rows=lower.active_rows, active_cols=lower.active_cols,
                                   pt_scale=lower.pt_scale)

def init_levels_after_bootstrap(input, hom_params, target_output_scale=None):
    """Initialize the active rows and cols for a fresh ciphertext. Its pt_scale is the input's, or
    target_output_scale if it is a number."""
    mod_chain = hom_params.mod_chain
    rows = copy.deepcopy(mod_chain.section_rows["pipeline"])
    if hom_params.slim_boot:
        rows += mod_chain.section_rows["boot_stc"]
    rows += mod_chain.section_rows["boot_base"]
    return input.make_copy(
        active_rows=mod_chain.full_active_rows[rows].tolist(),
        active_cols=mod_chain.full_active_cols[rows].tolist(),
        pt_scale=input.pt_scale if target_output_scale is None else Decimal(target_output_scale),
    )
