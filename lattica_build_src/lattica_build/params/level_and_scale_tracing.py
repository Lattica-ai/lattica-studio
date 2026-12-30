"""See `params/README.md` for usage details."""

import copy
import math
import warnings

import torch

from lattica_build.base_classes.hom_value import HomValue
from typing import Sequence, Tuple
from decimal import Decimal
from itertools import pairwise

from lattica_build.params.bootstrapping_params import (
    FAST26_GRID, SPECIAL_PRIME_BITS, supports_low_split,
)
from lattica_build.params.params import DecompositionType, ERR_STD
from lattica_build.params.primes_utils import get_primes_from_precisions_list


# A target_output_scale that costs an op's constants more than this many bits of precision draws a warning.
MAX_TARGET_PRECISION_LOSS_BITS = 10


class ModulusChain():

    def __init__(self, hom_params):
        self._set_pipeline_sections(hom_params)
        self.post_init()
        boot = hom_params.boot_params
        if boot is not None and boot.low_split and (
                not supports_low_split(hom_params.full_q_list_precision, hom_params.pt_scale)
                or boot.fast26 != (hom_params.full_q_list_precision == FAST26_GRID)):
            raise ValueError("The two-prime standalone StC requires five or six 30-bit levels at scale 2**30 "
                             "or six 26-bit levels")
        if boot is not None and boot.low_accuracy:
            if (hom_params.n != 32768 or hom_params.sk_hw != 1024 or hom_params.err_std != ERR_STD
                    or hom_params.decomposition_type != DecompositionType.HYBRID
                    or not boot.lcr_first_cts or len(self.section_rows["special_primes"]) < 2):
                raise ValueError("low_accuracy_boot requires N=32768, sk_hw=1024, err_std=3.2 and hybrid LCR keys")
            # Compare actual primes. Nominal row widths can underestimate the product.
            # The level-conserving keys use two special primes at full Q.
            # The backend checks the remaining keys at their individual levels.
            rows = self.get_all_rows()[:self.section_rows["special_primes"][0] + 2]
            qp = math.prod(int(p) for row in rows for p in self.factors_per_row[row])
            if qp > 1 << hom_params.max_log_qp:
                raise ValueError(f"low_accuracy_boot exceeds the {hom_params.max_log_qp}-bit logQP limit. Reduce the pipeline budget.")
        # the absolute rows the level tracing drops, in order (apply_drop_config)
        self.drop_order = []

    def _set_pipeline_sections(self, hom_params):
        boot_params = hom_params.boot_params
        before, after = ([], []) if boot_params is None else boot_params.chain_sections()
        self.mod_chain_sections = before + [("pipeline", hom_params.full_q_list_precision)] + after
        num_special_primes = 0
        rows = [row for _, q_list in self.mod_chain_sections for row in q_list]
        q_bits = sum(row[0] for row in rows)
        max_log_qp = hom_params.max_log_qp   # the most bits of QP a key may have: the preset's
        if hom_params.decomposition_type == DecompositionType.HYBRID:
            # A digit must fit the widest individual prime. A packed row (62, 31) has two 31-bit
            # factors, whereas (62,) needs two special primes even at the lowest level.
            widest_prime = max((a - b for row in rows for a, b in pairwise((*row, 0))), default=0)
            min_count = max(1, math.ceil(widest_prime / SPECIAL_PRIME_BITS))
            if q_bits + min_count * SPECIAL_PRIME_BITS > max_log_qp:
                raise ValueError(
                    f"The chain's {q_bits} bits and {min_count} special prime{'s' if min_count > 1 else ''} "
                    f"of {SPECIAL_PRIME_BITS} bits exceed max_log_qp={max_log_qp}: no switch key fits the top level.")
            # With a hybrid decomposition the chain holds the most special primes a key of one digit can have. The
            # whole chain in one digit needs no more than one special prime per 61 bits of it, plus one. The key must
            # also stay within max_log_qp: s special primes hold a digit of up to 61 s bits, and only a digit of more
            # than 61 (s - 1) bits needs all s, so 61 (s - 1) + 61 s <= max_log_qp.
            num_special_primes = min(q_bits // SPECIAL_PRIME_BITS + 1,
                                     (max_log_qp + SPECIAL_PRIME_BITS) // (2 * SPECIAL_PRIME_BITS))
        elif q_bits > max_log_qp:
            # Without special primes the widest modulus is the chain itself.
            raise ValueError(f"The chain's {q_bits} bits exceed max_log_qp={max_log_qp}.")
        # At full Q, the six-level 26-bit profile fits a fourth, shorter
        # special prime. Keep the same prefix for all lower levels.
        widths = [SPECIAL_PRIME_BITS] * num_special_primes
        if boot_params is not None and boot_params.fast26 and num_special_primes >= 4:
            widths[3] = 35
        self.special_prime_widths = tuple(widths)
        self.mod_chain_sections.append(["special_primes", tuple((bits,) for bits in widths)])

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
        if params.boot_params.slim_boot or params.input_holds_stc_rows:
            active_rows += self.section_rows["boot_stc"]
        held = 0
        for row in reversed(self.section_rows["boot_eval"]):
            if held >= params.input_eval_primes:
                break
            active_rows.append(row)
            held += len(self.full_q_list[row])
        active_rows += self.section_rows["boot_base"]
        return sorted(active_rows)   # in chain order: the StC rows of a CtS-first chain come before the pipeline's

    def get_init_cols(self, params, rows):
        """The active columns of a fresh input on rows (get_init_rows): all of them, except that when
        input_eval_primes ends inside an EvalMod row, that row's first columns are left out, the primes the chain
        drops first from it."""
        cols = self.full_active_cols[rows].clone()
        eval_rows = [i for i, row in enumerate(rows) if row in self.section_rows.get("boot_eval", [])]
        surplus = sum(len(self.full_q_list[rows[i]]) for i in eval_rows) - params.input_eval_primes
        if surplus > 0:
            cols[eval_rows[0], :surplus] = 0
        return cols.tolist()


def init_active_rows_cols(hom_params):
    """Initialize the active rows and cols for a fresh ciphertext."""
    mod_chain = hom_params.mod_chain
    rows = mod_chain.get_init_rows(hom_params)
    return mod_chain.full_active_rows[rows].tolist(), mod_chain.get_init_cols(hom_params, rows)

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
    if not any(map(any, new_cols)):
        raise ValueError(f"the chain has no level left: this level drop would leave the ciphertext no prime. "
                         f"{input.active_rows=}, {input.active_cols=}")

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
    if target_output_scale is a number, the op scales up by the factor that brings the output's pt_scale to it
    across the mod switch, which it needs. Each of its constants_sharing_target constants then loses
    log2(input scale / target) / constants_sharing_target bits, and more than MAX_TARGET_PRECISION_LOSS_BITS warns.

    """
    if target_output_scale is not None and not with_modswitch:
        raise ValueError(f"target_output_scale={target_output_scale} needs with_modswitch=True: without a mod switch "
                         f"a target only sets the constant's scale, which pt_scale does.")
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
        return res
    loss_bits = math.log2(Decimal(input.pt_scale) / Decimal(target_output_scale)) / constants_sharing_target
    if loss_bits > MAX_TARGET_PRECISION_LOSS_BITS:
        warnings.warn(f"target_output_scale={target_output_scale} costs each of the op's constants "
                      f"{loss_bits:.1f} bits of precision")
    # a Decimal: an int above 2^53 is rounded when the trace is written
    return res.make_copy(pt_scale=Decimal(target_output_scale))


def infer_constant_mul_modswitch(op, hom_params: 'HomParams', input: HomValue, with_modswitch: bool, rows_budget: Sequence[int] | None = None, constants_sharing_target: int = 1) -> HomValue:
    """infer_optional_modswitch for an op scaled up by op.pt_scale, which needs with_modswitch=False, or by
    op.target_output_scale, which sets op.pt_scale to the factor it resolves to."""
    if op.target_output_scale is None:
        if op.pt_scale is not None and with_modswitch:
            raise ValueError(f"pt_scale={op.pt_scale} needs with_modswitch=False: with a mod switch, set the "
                             f"output's scale with target_output_scale.")
        return infer_optional_modswitch(hom_params, input, with_modswitch, rows_budget, op.pt_scale)
    output = infer_optional_modswitch(hom_params, input, with_modswitch, rows_budget, None,
                                      op.target_output_scale, constants_sharing_target)
    dropped_prime = _get_config_for_row_or_col(
        hom_params.mod_chain, input.active_rows, input.active_cols, rows_budget=rows_budget)[2]
    op.pt_scale = Decimal(op.target_output_scale) * dropped_prime / Decimal(input.pt_scale)
    return output

def infer_modswitch_by_num_levels(hom_params: 'HomParams', input: HomValue, num_levels: int, rows_budget: Sequence[int], target_output_scale: int | None = None, constants_sharing_target: int = 1) -> HomValue:
    """Drop multiple rows/cols according to the `num_levels` param. If target_output_scale is a number, the
    output's pt_scale is it, which needs num_levels >= 1. constants_sharing_target is the number of the op's constants
    that share the target's factor."""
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

def infer_bootstrap(input, hom_params, target_output_scale=None):
    """The active rows and cols of a Bootstrap's or RingSwitch's output: the pipeline rows, the StC rows with SLIM,
    and the base word. Without SLIM, the bootstrap's StC takes one prime of the chain's StC section per DFT level of
    its slot count, so the section needs at least that many."""
    mod_chain = hom_params.mod_chain
    boot_params = hom_params.boot_params
    if not hom_params.slim_boot:
        stc_levels = len(boot_params.dft_split(input.n_slots))
        if boot_params.low_split:
            # The last FFT group already ran on the input before ModRaise.
            stc_levels -= 1
        if stc_levels > boot_params.stc_primes:
            raise ValueError(f"a bootstrap of {input.n_slots} slots has {stc_levels} StC levels, more than the "
                             f"chain's {boot_params.stc_primes} StC primes: give HomParams.boot_stc_primes at least "
                             f"{stc_levels}")
    rows = copy.deepcopy(mod_chain.section_rows["pipeline"])
    if hom_params.slim_boot:
        rows += mod_chain.section_rows["boot_stc"]
    rows += mod_chain.section_rows["boot_base"]
    return input.make_copy(
        active_rows=mod_chain.full_active_rows[rows].tolist(),
        active_cols=mod_chain.full_active_cols[rows].tolist(),
        pt_scale=input.pt_scale if target_output_scale is None else Decimal(target_output_scale),
    )
