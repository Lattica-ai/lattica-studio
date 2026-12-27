"""See `params/README.md` for usage details."""

from dataclasses import dataclass

BOOT_CONFIGURATION = {
    # EvalMod and StC prime sizes (bits); the CtS ones and the DFT level counts come
    # per slot count from BOOT_PARAMS_PER_N_SLOTS. A level-conserving chain lays out its
    # EvalMod and StC rows differently (LCR_EVAL_MOD_ROWS, LCR_STC_SCALE).
    # Also the size of q0: EvalMod running at scale q0 makes the division by
    # delta a free scale relabel; 53 is the smallest without accuracy loss.
    'eval_mod_scale' : 53,
    'stc_scale' : 30,

    'n_cosine_levels' : 5,
    'n_double_angle' : 3,
    'n_arcsine_levels' : 0,
    # Sparse-secret encapsulation: ModRaise switches q0 to an ephemeral secret
    # of this hamming weight, raises the modulus, and switches back, so the
    # wrap count |I| depends on it rather than on sk_hw. ModRaise always
    # encapsulates, so it must be nonzero.
    'sparse_secret_hw' : 32,
    # Bound on the ModRaise wrap count |I|. With the H=32 ephemeral secret, K=16 fails with
    # probability 2^-138.7 for 2^15 slots (eprint 2022/024).
    'k' : 16,

    # SLIM's headroom q0/|m| (its EvalMod sees the slots, and no StC sums its noise): 12 is the best at
    # every slot count measured (2**15 to 2**9); the others take theirs from BOOT_PARAMS_PER_N_SLOTS.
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
    # (LCR_EVAL_MOD_ROWS), tuned together with exit_scale at output scale 2**30. None: the slot count has no such chain.
    lcr_log_delta: int | None
    # On that chain, EvalMod's exit scale in bits. The double angles there drop primes that differ from their scales,
    # so the cosine is aimed so that EvalMod ends at 2**exit_scale. The StC then brings exit_scale - lcr_log_delta bits
    # down to the output scale: a higher exit keeps more precision in the double angles and leaves fewer bits to the
    # StC's plaintexts. Tuned per slot count at output scale 2**30, between the best REAL and the best COMPLEX exit.
    # None: the slot count has no such chain.
    exit_scale: int | None


# The bootstrap's parameters per number of slots, by log2(n_slots).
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
# A level-conserving chain's EvalMod rows: the cosine's five, then two 62-bit words (WORD_LIMIT_BITS) for the three
# double angles. Double angle i squares its input, of scale 2**s_(i-1), and drops primes of d_i bits, so
# s_(i-1) = (s_i + d_i) / 2, back from s_3 = exit. Double angle 1 keeps its input's scale when d_1 is about s_0, some 46
# bits, more than one word holds next to another prime, so it drops a prime of each word, 20 and 29 bits. Double angle
# 2 drops the first word's 42-bit prime, and double angle 3, whose error no later one doubles, the second word's 33-bit
# one. LCR_DOUBLE_ANGLE_ROWS: for each double angle, the EvalMod rows whose first remaining prime it drops.
LCR_EVAL_MOD_ROWS = ((53,),) * 5 + ((62, 42), (62, 33))
LCR_DOUBLE_ANGLE_ROWS = ((5, 6), (5,), (6,))
# A level-conserving chain's StC scale: its words hold two primes just below 2**31 (62-bit rows, WORD_LIMIT_BITS)
# rather than 2**30, so the StC has room for the bits the higher EvalMod exit leaves it.
LCR_STC_SCALE = 31


# The first CtS factor includes the sparse trace, for 64 terms at each packing.
LOW_ACCURACY_SLOTS = {
    12: SlotCountParams((4, 4, 4), 59, 7, 7, 43),
    13: SlotCountParams((4, 4, 5), 59, 7, 7, 43),
    14: SlotCountParams((4, 4, 6), 59, 7, 7, 43),
}
DEFAULT_LOW_ACCURACY_GRID = ((52, 26),) * 3
LOW_ACCURACY_SPECIAL_BITS = (61, 61, 61, 35)
LOW_ACCURACY_MAX_LOG_QP = 836


def validate_low_accuracy_special_primes(widths, g_base_bits):
    widths = tuple(widths or ())
    if (len(widths) < 2 or widths != LOW_ACCURACY_SPECIAL_BITS[:len(widths)]
            or g_base_bits != sum(widths)):
        raise ValueError("Invalid low_accuracy_boot special primes")


def validate_bootstrap_ring(n: int, low_accuracy: bool):
    expected = 2**15 if low_accuracy else 2**16
    if n != expected:
        raise ValueError(f"Bootstrap with low_accuracy_boot={low_accuracy} requires N={expected}, got N={n}")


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

    @staticmethod
    def get_q_base_precision() -> int:
        """Both profiles use the standard 53-bit base modulus for ModRaise."""
        return BOOT_CONFIGURATION['eval_mod_scale']

    @staticmethod
    def prefix_target(pt_scale, has_spare_prime: bool):
        """The low-accuracy input prefix can run directly up to and including 2**32."""
        if pt_scale <= 2**32:
            return None
        if not has_spare_prime:
            raise ValueError("Bootstrap input scale exceeds 2**32 at the base prime. "
                             "Leave one rescale prime available or reduce the scale before Bootstrap.")
        return 2**26

    @classmethod
    def for_slot_counts(cls, slim_boot: bool, slot_counts, n: int,
                        special_bits: int = 0, low_accuracy: bool = False) -> "BootstrappingParams":
        """The chain for bootstraps of these slot counts (each needs an entry in its profile): as
        many CtS and StC levels as the deepest split, and CtS primes as wide as the widest need.
        A bootstrap with a shallower split skips the levels it does not use.

        A DFT level is one of the matrix factors that CtS and StC are each split into. A regular one consumes one
        prime.

        When every bootstrap can run its first CtS DFT level level-conserving, which consumes no prime, the chain gets
        one CtS prime fewer and lcr_first_cts is set. The pipeline has one chain, so one bootstrap that cannot is
        enough to keep the prime. The conditions are:
        - the special primes have more bits than the profile threshold in all (special_bits, which is 0 under BV);
        - the chain has at least two DFT levels, so that one CtS prime remains;
        - every slot count's split has all of the chain's DFT levels: a bootstrap with fewer uses only part of a chain
          row, and the level-conserving level's keys are generated on whole rows;
        - every slot count's first CtS level has at most LCR_MAX_TERMS terms: 2**s diagonals for a first CtS factor of
          s stages, times the n / (2 n_slots) rotations of the SubSum trace, where n is the ring dimension."""
        slot_counts = list(slot_counts)
        if low_accuracy:
            validate_bootstrap_ring(n, low_accuracy)
            if special_bits < sum(LOW_ACCURACY_SPECIAL_BITS[:2]):
                raise ValueError("low_accuracy_boot needs at least two special primes for the first CtS factor")
        entries = [cls._n_slots_entry(n_slots, low_accuracy) for n_slots in slot_counts]
        dft_levels = max(len(entry.dft_split) for entry in entries)
        cts_scale = max(entry.cts_scale for entry in entries)
        params = cls(slim_boot, dft_levels=dft_levels, cts_scale=cts_scale, low_accuracy=low_accuracy)
        if special_bits <= params.lcr_min_special_bits or dft_levels == 1:
            return params
        for n_slots in slot_counts:
            split = params.dft_split(n_slots)
            trace_rotations = n // (2 * n_slots)
            if len(split) < dft_levels or 2 ** split[-1] * trace_rotations > LCR_MAX_TERMS:
                return params
        return cls(slim_boot, dft_levels=dft_levels, cts_scale=cts_scale, lcr_first_cts=True,
                   low_accuracy=low_accuracy)

    @staticmethod
    def _n_slots_entry(n_slots: int, low_accuracy: bool = False) -> SlotCountParams:
        log_n_slots = n_slots.bit_length() - 1
        table = LOW_ACCURACY_SLOTS if low_accuracy else BOOT_PARAMS_PER_N_SLOTS
        if n_slots <= 0 or n_slots != 1 << log_n_slots or log_n_slots not in table:
            raise ValueError(f"no bootstrap parameters for {n_slots} slots")
        return table[log_n_slots]

    def dft_split(self, n_slots: int) -> tuple[int, ...]:
        """The StC split (component sizes, stage 0 first; CtS takes it reversed) of a bootstrap of n_slots slots.
        BOOT_PARAMS_PER_N_SLOTS's split, which the chain must fit: as many levels and CtS primes as wide (for_slot_counts
        with n_slots among its slot counts does). SLIM: equal parts over all the chain's levels, since its StC runs on
        the input's own primes."""
        n_levels = self.dft_levels
        if not self.slim_boot:
            entry = self._n_slots_entry(n_slots, self.low_accuracy)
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
        after = [("boot_base", ((self.q_base_precision,),))]
        return (before, stc + after) if self.slim_boot else (before + stc, after)

    def log_delta_for(self, n_slots: int) -> int:
        """The headroom q0/|m| of a bootstrap of n_slots slots: SLIM's own (its EvalMod sees the slots),
        else its slot count's (fewer slots take more), the level-conserving one on a chain with the double-angle
        words."""
        if self.slim_boot:
            return BOOT_CONFIGURATION['log_delta_slim']
        entry = self._n_slots_entry(n_slots, self.low_accuracy)
        return entry.log_delta if self.double_angle_rows is None else entry.lcr_log_delta

    def exit_scale_for(self, n_slots: int) -> int | None:
        """EvalMod's exit scale, in bits, of a bootstrap of n_slots slots on a level-conserving chain, whose double
        angles drop the primes of their own words (LCR_EVAL_MOD_ROWS); None on the other chains, where EvalMod ends at
        its own scale."""
        if self.double_angle_rows is None:
            return None
        return self._n_slots_entry(n_slots, self.low_accuracy).exit_scale

    def __init__(self, slim_boot: bool, dft_levels: int, cts_scale: int,
                 lcr_first_cts: bool = False, low_accuracy: bool = False) -> None:
        """real_boot: the slots hold real values, so one EvalMod over the real part does
        (complex slots take two, on the real and imaginary parts); two or more real ciphertexts
        go through in pairs, as the two parts of one complex ciphertext. slim_boot: StC first,
        at the bottom of the chain, then ModRaise, CtS and EvalMod. dft_levels, cts_scale:
        the CtS and StC level count and the CtS prime size; for_slot_counts picks them.
        lcr_first_cts: the first CtS level is level-conserving, so it consumes no prime and the chain has one CtS
        prime fewer; for_slot_counts picks it. low_accuracy selects the N=32768 profile."""
        for name, value in (("dft_levels", dft_levels), ("cts_scale", cts_scale)):
            if not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"the bootstrap chain needs {name}, an int >= 1; got {value!r}. A pipeline's serialize sets it "
                    f"(HomParams.to_dict records it); for params built directly, for_slot_counts with the slot counts "
                    f"they bootstrap gives it.")
        if low_accuracy and (slim_boot or dft_levels != 3 or cts_scale != 59):
            raise ValueError("low_accuracy_boot requires the three-stage CtS-first profile")
        self.low_accuracy = low_accuracy
        self.lcr_min_special_bits = 115 if low_accuracy else LCR_MIN_SPECIAL_BITS
        self.slim_boot = slim_boot
        self.stc_scale = BOOT_CONFIGURATION['stc_scale']
        self.eval_mod_scale = 39 if low_accuracy else self.get_q_base_precision()
        self.cts_scale = cts_scale
        self.n_double_angle = 4 if low_accuracy else BOOT_CONFIGURATION['n_double_angle']
        self.subsum_max_stage_size = BOOT_CONFIGURATION['subsum_max_stage_size']
        # A narrower baby step reduces rotation key memory at the 32K ring's larger digit count.
        self.baby_giant_ratio = 3 if low_accuracy else BOOT_CONFIGURATION['baby_giant_ratio']
        self.arcsine_correction = BOOT_CONFIGURATION['n_arcsine_levels'] > 0

        self.dft_levels = dft_levels
        self.lcr_first_cts = lcr_first_cts
        self.n_cosine_levels = 4 if low_accuracy else BOOT_CONFIGURATION['n_cosine_levels']
        self.n_arcsine_levels = BOOT_CONFIGURATION['n_arcsine_levels']
        self.cts_q_list_precision = ((62, 31),) if low_accuracy else self.get_q_list_precision(
            self.cts_scale, self.dft_levels - self.lcr_first_cts)
        # Packed double angles need an exit scale at each supported slot count.
        # All low-accuracy splits have one, as do the four-level standard splits.
        self.cosine_rescale_rows = None
        if low_accuracy:
            # Six FFT stages run on q0 before the lift. The two remaining
            # CtS rescales share a word, as do the two StC rescales.
            self.stc_scale = 23
            # T2 drops one prime from each of the first two words together.
            # The fourth product leaves 22 bits for the first doubling.
            self.eval_mod_q_list_precision = ((58, 38), (60, 39), (61, 22), (62, 39), (61, 23))
            self.cosine_rescale_rows = ((0, 1), (0,), (1,), (2,))
            self.double_angle_rows = ((3, 2), (3,), (4,), (4,))
        elif self.lcr_first_cts and not self.slim_boot and all(
                entry.exit_scale is not None for entry in BOOT_PARAMS_PER_N_SLOTS.values()
                if len(entry.dft_split) == dft_levels):
            self.stc_scale = LCR_STC_SCALE
            self.eval_mod_q_list_precision = LCR_EVAL_MOD_ROWS
            self.double_angle_rows = LCR_DOUBLE_ANGLE_ROWS
        else:
            self.eval_mod_q_list_precision = self.get_q_list_precision(self.eval_mod_scale, self.n_cosine_levels + self.n_double_angle + self.n_arcsine_levels)
            self.double_angle_rows = None
        self.stc_q_list_precision = ((46, 23),) if low_accuracy else self.get_q_list_precision(
            self.stc_scale, self.dft_levels)
        self.k = BOOT_CONFIGURATION['k']
        self.sparse_secret_hw = BOOT_CONFIGURATION['sparse_secret_hw']
        self.q_list_precision = self.cts_q_list_precision +  self.eval_mod_q_list_precision + self.stc_q_list_precision
        self.q_base_precision = self.get_q_base_precision()
        self.modulus = sum(row[0] for row in self.q_list_precision) + self.q_base_precision
        # The tree evaluates degree d in ceil(log2(d + 1)) levels: n levels fit degree 2^n - 1.
        # The cosine is even (in y = x - 1/(4K), evaluated through z = T_2(y)), so its top degree is 2^n - 2.
        # Degree 2^n - 8 (24 at 5 levels) takes the same levels with fewer ciphertext products.
        self.cosine_deg = 12 if low_accuracy else 2 ** self.n_cosine_levels - 8
        self.arcsine_deg = 2 ** self.n_arcsine_levels - 1   # 0 without an arcsine
