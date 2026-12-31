"""See `params/README.md` for usage details."""

from dataclasses import dataclass

BOOT_CONFIGURATION = {
    'n_cosine_levels' : 5,
    'n_double_angle' : 3,
    'n_arcsine_levels' : 0,
    # Bound on the ModRaise wrap count |I|. With FULL_PRECISION's H=32 ephemeral secret, K=16 fails with
    # probability 2^-138.7 for 2^15 slots (eprint 2022/024).
    'k' : 16,

    # SLIM's headroom q0/|m| (its EvalMod sees the slots, and no StC sums its noise): 12 is the best at
    # every slot count measured (2**15 to 2**9); the others take theirs from their profile's per_n_slots.
    'log_delta_slim' : 12,

    # SubSum stage size cap and the DFTs' baby-step/giant-step ratio. 8 puts the 31-32 diagonal
    # factors on 16x2 grids (one giant step) rather than 8x4 (three), since a giant step costs
    # several baby steps.
    'subsum_max_stage_size' : 8,
    'baby_giant_ratio' : 8,
}

@dataclass(frozen=True)
class SlotCountParams:
    """A bootstrap's parameters for one slot count."""
    # The StC split of the log2(n_slots) FFT stages: component sizes, stage 0 first. CtS uses the same components in
    # reverse order, so both share their rotation keys.
    dft_split: tuple[int, ...]
    # The smallest CtS prime, in bits, that keeps the bootstrap at its error floor with that split. One level needs a
    # wider CtS prime: its single factor takes the whole CtS normalization.
    cts_scale: int
    # The headroom q0/|m|, in bits. Each bit divides the sine's cubic error (~6.6 m**3 / 4**log_delta, m: a coefficient
    # EvalMod sees; for REAL the slots' mean lands on the constant one) by 4 but doubles EvalMod's noise, which StC sums
    # over the coefficients. Fewer slots leave less noise to sum and give larger coefficients, so they take more. Tuned
    # per slot count on zero-mean amplitude-1 data, on a chain with one EvalMod row per level. An input with only q0
    # left must be at most 2 * q0 / 2**log_delta.
    log_delta: int
    # The headroom on a level-conserving chain whose double angles drop the primes of their own words
    # (BootPrecision.eval_mod_rows), tuned together with exit_scale at output scale 2**30. None: the slot count has no
    # such chain.
    lcr_log_delta: int | None
    # On that chain, EvalMod's exit scale in bits. The double angles there drop primes that differ from their scales,
    # so the cosine is aimed so that EvalMod ends at 2**exit_scale. The StC then brings exit_scale - lcr_log_delta bits
    # down to the output scale: a higher exit keeps more precision in the double angles and leaves fewer bits to the
    # StC's plaintexts. Tuned per slot count at output scale 2**30, between the best REAL and the best COMPLEX exit.
    # None: the slot count has no such chain.
    exit_scale: int | None


# FULL_PRECISION's parameters per number of slots, by log2(n_slots).
BOOT_PARAMS_PER_N_SLOTS = {
    5:  SlotCountParams((5,), 55, 9, None, None),
    6:  SlotCountParams((3, 3), 44, 8, None, None),
    7:  SlotCountParams((3, 4), 45, 8, None, None),
    8:  SlotCountParams((3, 5), 46, 7, None, None),
    9:  SlotCountParams((4, 5), 47, 7, None, None),
    10: SlotCountParams((3, 3, 4), 45, 7, None, None),
    11: SlotCountParams((3, 3, 5), 46, 6, None, None),
    12: SlotCountParams((3, 3, 3, 3), 45, 6, 5, 61),
    13: SlotCountParams((3, 3, 3, 4), 46, 5, 5, 61),
    14: SlotCountParams((3, 3, 4, 4), 47, 5, 4, 59),
    15: SlotCountParams((3, 4, 4, 4), 47, 4, 3, 58),
}


# The most terms the level-conserving first CtS level sums. A term is one diagonal of the first CtS factor, taken once
# per rotation of the SubSum trace in a sparse bootstrap.
LCR_MAX_TERMS = 192
# The level-conserving first CtS level's keys need special primes of more than this many bits in all.
LCR_MIN_SPECIAL_BITS = 170
SPECIAL_PRIME_BITS = 61


@dataclass(frozen=True)
class BootPrecision:
    """How precise a bootstrap is, and the chain it needs for that.
    eval_mod_scale: the EvalMod prime size in bits, which is also q0's: EvalMod running at scale q0 makes the division
    by delta a free scale relabel. stc_scale: the StC prime size. per_n_slots: the parameters of each slot count, by
    log2(n_slots); the profile bootstraps only these slot counts. On a level-conserving chain whose slot counts all
    have an exit scale, EvalMod runs on eval_mod_rows (the cosine's rows, then the double angles'), double angle i
    drops the first active prime of each EvalMod row listed in double_angle_rows[i], and the StC primes take
    exit_stc_scale bits. Other chains have one eval_mod_scale row per EvalMod level. With base_host_bits, the base word
    holds a pipeline prime of that many bits before q0, so the pipeline's last level runs on one limb.
    lcr_min_special_bits: the level-conserving CtS keys need special primes P' of more than this many bits in all.
    Their key noise, about T N |m| q0 e / P' for T terms of plaintexts m at the CtS scale, must stay below the
    bootstrap's own error. sparse_secret_hw: the hamming weight of ModRaise's ephemeral secret (sparse-secret
    encapsulation: ModRaise switches q0 to that secret, raises the modulus, and switches back, so the wrap count |I|
    depends on it rather than on sk_hw)."""
    eval_mod_scale: int
    stc_scale: int
    per_n_slots: dict[int, SlotCountParams]
    lcr_min_special_bits: int
    sparse_secret_hw: int
    eval_mod_rows: tuple[tuple[int, ...], ...] | None = None
    double_angle_rows: tuple[tuple[int, ...], ...] | None = None
    exit_stc_scale: int | None = None
    base_host_bits: int | None = None


# The general-purpose bootstrap, about 18 to 21 bits. q0 = 53 bits is the smallest without accuracy loss. The
# level-conserving keys' noise at N = 2**16, q0 = 2**53, 192 terms and plaintexts up to 2**60 is about 2**-42 with
# three 61-bit special primes, well below the ModDown's rounding, but about 2**19 with two.
# Its EvalMod rows on a level-conserving chain are the cosine's five, then two 62-bit words (WORD_LIMIT_BITS) for
# the three double angles. Double angle i squares its input, of scale 2**s_(i-1), and drops primes of d_i bits, so
# s_(i-1) = (s_i + d_i) / 2, back from s_3 = exit. Double angle 1 keeps its input's scale when d_1 is about s_0,
# some 46 bits, more than one word holds next to another prime, so it drops a prime of each word, 20 and 29 bits.
# Double angle 2 drops the first word's 42-bit prime, and double angle 3, whose error no later one doubles, the
# second word's 33-bit one. The StC words there hold two primes just below 2**31 (62-bit rows) rather than 2**30,
# so the StC has room for the bits the higher EvalMod exit leaves it.
FULL_PRECISION = BootPrecision(eval_mod_scale=53, stc_scale=30, per_n_slots=BOOT_PARAMS_PER_N_SLOTS,
                               lcr_min_special_bits=LCR_MIN_SPECIAL_BITS, eval_mod_rows=((53,),) * 5 + ((62, 42), (62, 33)),
                               double_angle_rows=((5, 6), (5,), (6,)), exit_stc_scale=31, sparse_secret_hw=32)

# A lower-precision profile for bootstraps with an activation and the next linear layers inside, after EvalMod
# (HomFusedBootstrap), at 2**12 to 2**14 slots and N = 2**15. The activation's coefficients take EvalMod's inverse
# sine, so the sine's distortion costs no precision, and log_delta is the smallest that keeps the sine invertible on
# inputs a little above 1 in magnitude: D sin(2 pi m / D) / (2 pi) increases on |m| < D / 4, so D = 2**3 covers
# |m| < 2, where 2**2 stops at 1. No slot count has an exit scale: EvalMod has one 31-bit prime per level, two to a
# word, and the fused bootstrap aims EvalMod's end at its activation's first prime. q0 has 31 bits too. The StC primes
# have 26 bits, the pipeline scale, as has the prime the base word holds before q0: a fused bootstrap takes its levels
# after EvalMod from the StC primes, then the pipeline's, then that prime, and for_slot_counts gives the StC section
# the primes that put its output on q0, the next bootstrap's input. A fresh input that holds the StC rows
# (input_holds_stc_rows) has the same levels, for a first layer without a bootstrap. The CtS takes each split
# reversed, so its level-conserving first level has 2**3 diagonals times 4 trace rotations at 2**12 slots, 2**4 times
# 2 at 2**13 and 2**5 at 2**14: 32 terms each. Its other two levels share one word of two 31-bit primes. The ephemeral
# secret s~ has hamming weight h = 30. With b and a centered mod q0, every coefficient of b + a s~ is then below
# (h + 1) q0 / 2 = (K - 1/2) q0 in magnitude, so the value EvalMod sees stays inside the cosine's domain even for the
# largest messages, and ModRaise cannot fail. The level-conserving keys' noise with two special primes is far below
# this bootstrap's error.
LOW_PRECISION = BootPrecision(eval_mod_scale=31, stc_scale=26, per_n_slots={
    12: SlotCountParams((4, 5, 3), 31, 3, None, None),
    13: SlotCountParams((4, 5, 4), 31, 3, None, None),
    14: SlotCountParams((4, 5, 5), 31, 3, None, None),
}, lcr_min_special_bits=100, sparse_secret_hw=30, base_host_bits=26)


# A stand-alone CtS-first refresh. Seven bits of headroom keep the sine's cubic
# error below 0.00041 even for constant unit inputs. The split below is for StC.
# CtS moves one more stage into the first factor alongside the sparse trace,
# for 64 terms at each packing. The other two factors each consume one prime.
FAST26_GRID = ((52, 26),) * 3
LOW_SPLIT_GRIDS = (((60, 30), (60, 30), (30,)), ((60, 30),) * 3)


def supports_low_split(grid, pt_scale):
    """The 26-bit rescale primes are independent of the incoming message scale."""
    return grid == FAST26_GRID or (pt_scale == 2**30 and grid in LOW_SPLIT_GRIDS)


def fast26_prefix_target(pt_scale, has_spare_prime):
    """Normalize unusually large scales before dropping to q0, only when necessary."""
    if pt_scale <= 2**32:
        return None
    if not has_spare_prime:
        raise ValueError("Fast bootstrap input scale exceeds 2**32 at the base prime. "
                         "Leave one rescale prime available or reduce the scale before Bootstrap.")
    return 2**26


LOW_ACCURACY_SLOTS = {
    12: SlotCountParams((4, 5, 3), 42, 7, 7, 51),
    13: SlotCountParams((4, 5, 4), 42, 7, 7, 51),
    14: SlotCountParams((4, 5, 5), 42, 7, 7, 51),
}
# Four levels for the even degree-14 cosine, then four doublings. The last
# three share the standard two packed words. The first drops 43 bits.
# At Q = 47 + 84 + 355 + 78 + 150 nominal bits, two 61-bit special
# primes fit. The LCR uses those same two primes (threshold 115 bits).
LOW_ACCURACY_EVAL_ROWS = ((47,),) * 4 + ((43,), (62, 42), (62, 33))
LOW_ACCURACY_ANGLE_ROWS = ((4,), (5, 6), (5,), (6,))

GENERIC_LOW_ACCURACY = BootPrecision(
    eval_mod_scale=47, stc_scale=26, per_n_slots=LOW_ACCURACY_SLOTS,
    lcr_min_special_bits=115, sparse_secret_hw=32, eval_mod_rows=LOW_ACCURACY_EVAL_ROWS,
    double_angle_rows=LOW_ACCURACY_ANGLE_ROWS, exit_stc_scale=26)


def bootstrap_precision(low_precision: bool, low_accuracy: bool) -> BootPrecision:
    if low_accuracy:
        if low_precision:
            raise ValueError("low_accuracy_boot is a standalone profile and conflicts with low_precision_boot")
        return GENERIC_LOW_ACCURACY
    return LOW_PRECISION if low_precision else FULL_PRECISION


class BootstrappingParams:

    @staticmethod
    def get_q_list_precision(scale: int, levels: int):
        if scale < 25 or scale > 62:
            raise ValueError(f"scale must be in the range [25, 62]; got {scale}.")
        if levels <= 0:
            raise ValueError(f"levels must be > 0; got {levels}.")
        if scale < 32:
            half_levels = levels // 2
            extra_level = levels % 2
            return tuple((2 * scale, scale,) for _ in range(half_levels)) + tuple((scale,) for _ in range(extra_level))
        return tuple((scale,) for _ in range(levels))

    @classmethod
    def for_slot_counts(cls, slim_boot: bool, slot_counts, n: int,
                        hybrid: bool, full_q_list_precision, max_log_qp: int, low_precision: bool = False, fused_levels: int = 0,
                        pipeline_primes: int = 0, stc_primes: int | None = None,
                        complex_slots: bool = False, low_accuracy: bool = False) -> "BootstrappingParams":
        """The chain for bootstraps of these slot counts (each needs an entry in the profile's per_n_slots): as
        many CtS and StC levels as the deepest split, and CtS primes as wide as the widest need.
        A bootstrap with a shallower split skips the levels it does not use.

        The StC section has stc_primes primes when given. Without a fused bootstrap (HomFusedBootstrap) in the
        pipeline it has one per DFT level. With fused bootstraps it has fused_levels - pipeline_primes - h primes:
        fused_levels is the most levels one of them runs after EvalMod (0 without one), pipeline_primes counts the
        pipeline rows' primes, and h is 1 when the base word holds a prime before q0 (base_host_bits), else 0. A fused
        bootstrap takes its levels from the StC primes, then the pipeline's, then that prime, so with this many StC
        primes its output is on q0. The section keeps at least one prime, at whose scale EvalMod ends. A fused
        bootstrap of fewer levels leaves the first StC primes out. A pipeline that uses levels between a fused
        bootstrap and the next one gives stc_primes itself.

        A DFT level is one of the matrix factors that CtS and StC are each split into. A regular one consumes one
        prime.

        When every bootstrap can run its first CtS DFT level level-conserving, which consumes no prime, the chain gets
        one CtS prime fewer and lcr_first_cts is set. The pipeline has one chain, so one bootstrap that cannot is
        enough to keep the prime. The conditions are:
        - the decomposition is hybrid (hybrid): the level's keys need special primes, which only such a chain has;
        - the level's keys are within max_log_qp. They hold the whole level-conserving chain, the pipeline's rows
          (full_q_list_precision) included, and the fewest special primes of more than the profile’s lcr_min_special_bits bits in
          all;
        - the chain has at least two DFT levels, so that one CtS prime remains;
        - every slot count's split has all of the chain's DFT levels: a bootstrap with fewer uses only part of a chain
          row, and the level-conserving level's keys are generated on whole rows;
        - every slot count's first CtS level has at most LCR_MAX_TERMS terms: 2**s diagonals for a first CtS factor of
          s stages, times the n / (2 n_slots) rotations of the SubSum trace, where n is the ring dimension.

        A SLIM chain gets the join word (slim_join) when a bootstrap takes complex slots (complex_slots) and every slot
        count is below n / 2, a proper subring: there EvalMod runs once, on the real and imaginary parts side by side."""
        pipeline_grid = tuple(map(tuple, full_q_list_precision))
        slot_counts = list(slot_counts)
        if low_accuracy and (n != 32768 or not hybrid or fused_levels):
            raise ValueError("low_accuracy_boot requires N=32768, hybrid keys and standalone bootstraps")
        profile = bootstrap_precision(low_precision, low_accuracy)
        entries = [cls._n_slots_entry(n_slots, profile) for n_slots in slot_counts]
        dft_levels = max(len(entry.dft_split) for entry in entries)
        cts_scale = max(entry.cts_scale for entry in entries)
        if low_accuracy and stc_primes == 2:
            cts_scale = 59
        slim_join = slim_boot and complex_slots and all(2 * n_slots < n for n_slots in slot_counts)
        if stc_primes is None and fused_levels:
            hosted = profile.base_host_bits is not None
            stc_primes = max(1, fused_levels - pipeline_primes - hosted)
        params = cls(slim_boot, dft_levels=dft_levels, cts_scale=cts_scale, low_precision=low_precision,
                     low_accuracy=low_accuracy, slim_join=slim_join, stc_primes=stc_primes,
                     pipeline_primes=pipeline_primes, pipeline_grid=pipeline_grid)
        if not hybrid or dft_levels == 1:
            return params
        for n_slots in slot_counts:
            split = params.cts_split(n_slots)
            trace_rotations = n // (2 * n_slots)
            if len(split) < dft_levels or 2 ** split[-1] * trace_rotations > LCR_MAX_TERMS:
                return params
        lcr_params = cls(slim_boot, dft_levels=dft_levels, cts_scale=cts_scale, lcr_first_cts=True,
                   low_precision=low_precision, low_accuracy=low_accuracy, slim_join=slim_join, stc_primes=stc_primes,
                   pipeline_primes=pipeline_primes, pipeline_grid=pipeline_grid)
        before, after = lcr_params.chain_sections()
        sections = before + [("pipeline", full_q_list_precision)] + after
        q_bits = sum(row[0] for _, q_list in sections for row in q_list)
        special_bits = (profile.lcr_min_special_bits // SPECIAL_PRIME_BITS + 1) * SPECIAL_PRIME_BITS
        return lcr_params if q_bits + special_bits <= max_log_qp else params

    @staticmethod
    def _n_slots_entry(n_slots: int, profile: BootPrecision) -> SlotCountParams:
        log_n_slots = n_slots.bit_length() - 1
        if n_slots <= 0 or n_slots != 1 << log_n_slots or log_n_slots not in profile.per_n_slots:
            raise ValueError(f"the bootstrap precision has no parameters for {n_slots} slots; it has them for "
                             f"{sorted(2 ** k for k in profile.per_n_slots)}")
        return profile.per_n_slots[log_n_slots]

    def cts_split(self, n_slots: int) -> tuple[int, ...]:
        """CtS grouping for LCR planning, in reverse execution order."""
        split = self.dft_split(n_slots)
        return (4, 4, split[-1] + 1) if self.low_accuracy else split

    def dft_split(self, n_slots: int) -> tuple[int, ...]:
        """The StC split (component sizes, stage 0 first) of a bootstrap of n_slots slots.
        Its profile's split, which the chain must fit: as many levels and CtS primes as wide (for_slot_counts
        with n_slots among its slot counts does). SLIM: equal parts over all the chain's levels, since its StC runs on
        the input's own primes."""
        n_levels = self.dft_levels
        if not self.slim_boot:
            entry = self._n_slots_entry(n_slots, self.profile)
            if len(entry.dft_split) > n_levels or entry.cts_scale > self.cts_scale:
                # fewer levels than the split would mean far more diagonals per DFT factor, and a CtS prime
                # narrower than the split needs loses precision
                raise ValueError(
                    f"the bootstrap chain ({n_levels} DFT levels, {self.cts_scale}-bit CtS primes) does not fit the "
                    f"{n_slots}-slot bootstrap's split {entry.dft_split} ({entry.cts_scale}-bit CtS primes): build it "
                    f"with for_slot_counts including {n_slots}")
            return entry.dft_split
        log_n_slots = n_slots.bit_length() - 1
        if not 1 <= n_levels <= log_n_slots:
            raise ValueError(
                f"bootstrapping {n_slots} slots needs log2(n_slots) >= the {self.dft_levels} DFT levels")
        q, r = divmod(log_n_slots, n_levels)
        return (q + 1,) * r + (q,) * (n_levels - r)

    def chain_sections(self) -> tuple[list, list]:
        """The bootstrap's sections, (name, q_list_precision), before the pipeline's in the chain and after it. The
        chain is in the order the rescales consume it, so each rescale drops the first active row: CtS, EvalMod and
        StC, then the pipeline's, then q0. SLIM's StC runs on its input, so it comes after the pipeline's."""
        stc = [("boot_stc", self.stc_q_list_precision)]
        before = [("boot_cts", self.cts_q_list_precision), ("boot_eval", self.eval_mod_q_list_precision)]
        after = [("boot_base", (self.base_row_precision,))]
        return (before, stc + after) if self.slim_boot else (before + stc, after)

    def log_delta_for(self, n_slots: int) -> int:
        """The headroom q0/|m| of a bootstrap of n_slots slots: SLIM's own (its EvalMod sees the slots),
        else its slot count's (fewer slots take more), the level-conserving one on a chain with the double-angle
        words."""
        if self.slim_boot:
            return BOOT_CONFIGURATION['log_delta_slim']
        entry = self._n_slots_entry(n_slots, self.profile)
        return entry.log_delta if self.double_angle_rows is None else entry.lcr_log_delta

    def exit_scale_for(self, n_slots: int) -> int | None:
        """EvalMod's exit scale, in bits, of a bootstrap of n_slots slots on a chain that runs EvalMod on the profile's
        eval_mod_rows; None on the other chains, where EvalMod ends at its own scale."""
        if self.double_angle_rows is None:
            return None
        if self.low_split:
            return 43 if self.fast26 else 47
        return self._n_slots_entry(n_slots, self.profile).exit_scale

    @staticmethod
    def local_stc_stages(n_slots: int) -> int:
        """FFT stages left after the low-accuracy prefix on the input base prime."""
        return {4096: 6, 8192: 7, 16384: 8}[n_slots]

    def __init__(self, slim_boot: bool, dft_levels: int, cts_scale: int,
                 lcr_first_cts: bool = False, low_precision: bool = False,
                 slim_join: bool = False, stc_primes: int | None = None, low_accuracy: bool = False,
                 pipeline_primes: int = 0, pipeline_grid: tuple[tuple[int, ...], ...] = ()) -> None:
        """A bootstrap reads its input's slot type: real slots take one EvalMod, over the real part
        (complex slots take two, on the real and imaginary parts); two or more real ciphertexts
        go through in pairs, as the two parts of one complex ciphertext. slim_boot: StC first,
        at the bottom of the chain, then ModRaise, CtS and EvalMod. dft_levels, cts_scale:
        the CtS and StC level count and the CtS prime size; for_slot_counts picks them.
        lcr_first_cts: the first CtS level is level-conserving, so it consumes no prime and the chain has one CtS
        prime fewer; for_slot_counts picks it. low_precision: True picks the LOW_PRECISION profile, False
        FULL_PRECISION. low_accuracy selects the standalone N=32768 refresh.
        slim_join: SLIM with complex slots on a subring runs EvalMod once, on the real and imaginary parts side by side,
        and then joins them with a plaintext multiply, whose rescale drops a prime of a word after EvalMod's. That
        plaintext is the one CtS-first multiplies into its first StC factor, so the word takes an StC prime's size;
        for_slot_counts picks it. stc_primes: the StC section's primes, which for_slot_counts picks; None: one per DFT
        level."""
        for name, value in (("dft_levels", dft_levels), ("cts_scale", cts_scale)):
            if not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"the bootstrap chain needs {name}, an int >= 1; got {value!r}. A pipeline's serialize sets it "
                    f"(HomParams.to_dict records it); for params built directly, for_slot_counts with the slot counts "
                    f"they bootstrap gives it.")
        self.slim_boot = slim_boot
        self.low_split = low_accuracy and stc_primes == 2
        if low_accuracy and (slim_boot or slim_join or stc_primes not in (None, 2, 3)
                             or (dft_levels, cts_scale) != (3, 59 if self.low_split else 42)):
            raise ValueError("low_accuracy_boot requires the three-stage standalone CtS-first profile")
        self.low_accuracy = low_accuracy
        self.profile = profile = bootstrap_precision(low_precision, low_accuracy)
        self.stc_scale = profile.stc_scale
        self.eval_mod_scale = profile.eval_mod_scale
        self.lcr_min_special_bits = profile.lcr_min_special_bits
        self.cts_scale = cts_scale
        self.n_double_angle = 4 if low_accuracy else BOOT_CONFIGURATION['n_double_angle']
        self.subsum_max_stage_size = BOOT_CONFIGURATION['subsum_max_stage_size']
        # A narrower baby step reduces rotation key memory at the 32K ring's larger digit count.
        self.baby_giant_ratio = 3 if low_accuracy else BOOT_CONFIGURATION['baby_giant_ratio']
        self.arcsine_correction = BOOT_CONFIGURATION['n_arcsine_levels'] > 0

        self.dft_levels = dft_levels
        self.lcr_first_cts = lcr_first_cts
        self.slim_join = slim_join
        self.n_cosine_levels = 4 if low_accuracy else BOOT_CONFIGURATION['n_cosine_levels']
        self.n_arcsine_levels = BOOT_CONFIGURATION['n_arcsine_levels']
        self.cts_q_list_precision = self.get_q_list_precision(self.cts_scale, self.dft_levels - self.lcr_first_cts)
        # The profile's EvalMod rows need every slot count's exit scale. A chain's DFT level count is its slot counts'
        # split length; the chains of a level count whose splits lack exits keep one EvalMod row per level.
        if self.lcr_first_cts and not self.slim_boot and all(
                entry.exit_scale is not None for entry in profile.per_n_slots.values()
                if len(entry.dft_split) == dft_levels):
            self.stc_scale = profile.exit_stc_scale
            self.eval_mod_q_list_precision = profile.eval_mod_rows
            self.double_angle_rows = profile.double_angle_rows
        else:
            self.eval_mod_q_list_precision = self.get_q_list_precision(self.eval_mod_scale, self.n_cosine_levels + self.n_double_angle + self.n_arcsine_levels)
            self.double_angle_rows = None
        if slim_join:
            self.eval_mod_q_list_precision += ((self.stc_scale,),)
        self.stc_primes = self.dft_levels if stc_primes is None else stc_primes
        self.stc_q_list_precision = self.get_q_list_precision(self.stc_scale, self.stc_primes)
        self.k = BOOT_CONFIGURATION['k']
        self.sparse_secret_hw = profile.sparse_secret_hw
        # None uses the ordinary one-factor-per-level cosine schedule.
        self.cosine_rescale_rows = None
        self.short_prefix = self.low_split and pipeline_primes == 6
        self.fast26 = self.short_prefix and pipeline_grid == FAST26_GRID
        if self.low_split:
            # The prefix runs on q0. CtS consumes one packed row after its
            # level-conserving factor. StC consumes one packed row as well.
            self.eval_mod_scale = 39
            self.cts_q_list_precision = ((62, 31),)
            if self.fast26:
                self.stc_scale = 23
                self.stc_q_list_precision = ((46, 23),)
            if pipeline_primes == 6:
                # T2 takes one prime from each of the first two words in one
                # fused rescale. The next two products release those words.
                # The fourth product leaves 22 bits for the first doubling.
                self.cosine_rescale_rows = ((0, 1), (0,), (1,), (2,))
                self.eval_mod_q_list_precision = ((58, 38), (60, 39), (61, 22), (62, 39), (61, 23))
                self.double_angle_rows = ((3, 2), (3,), (4,), (4,))
            else:
                self.eval_mod_q_list_precision = ((39,),) * 3 + ((62, 23), (61, 26), (62, 42))
                self.double_angle_rows = ((4,), (5, 3), (5,), (4,))
        self.q_list_precision = self.cts_q_list_precision +  self.eval_mod_q_list_precision + self.stc_q_list_precision
        # The standalone prefix needs extra precision at q0 before the lift.
        self.q_base_precision = self.eval_mod_scale
        if self.low_split:
            self.q_base_precision = 53 if self.fast26 else 57
        # The base word: q0, or a hosted pipeline prime and q0. The hosted prime comes first, so a pipeline rescale
        # drops it and leaves q0.
        self.base_row_precision = (self.q_base_precision,)
        if profile.base_host_bits is not None:
            self.base_row_precision = (profile.base_host_bits + self.q_base_precision, self.q_base_precision)
        # The tree evaluates degree d in ceil(log2(d + 1)) levels: n levels fit degree 2^n - 1.
        # The cosine is even (in y = x - 1/(4K), evaluated through z = T_2(y)), so its top degree is 2^n - 2.
        # Portable EvalMod uses the generic even Chebyshev tree. Degree 26
        # fits the existing five cosine levels, including on SLIM chains.
        self.cosine_deg = 14 if low_accuracy else 26
        if self.low_split:
            self.cosine_deg = 12
        self.arcsine_deg = 2 ** self.n_arcsine_levels - 1   # 0 without an arcsine
