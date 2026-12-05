"""See `params/README.md` for usage details."""

import math
from dataclasses import dataclass

BOOT_CONFIGURATION = {
    'n_cosine_levels' : 5,
    'n_double_angle' : 3,
    'n_arcsine_levels' : 0,
    # Bound on the ModRaise wrap count |I|. With the "full" profile's H=32 ephemeral secret, K=16 fails with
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

# Per number of slots, by log2(n_slots): the StC split of the log2(n_slots) FFT stages
# (component sizes, stage 0 first; CtS uses the same components in reverse order, so both
# share their rotation keys) and the smallest CtS prime, in bits, that keeps the bootstrap
# at its error floor with that split. One level needs a wider CtS prime:
# its single factor takes the whole CtS normalization. Last, log_delta, the headroom q0/|m|:
# each bit divides the sine's cubic error (~6.6 m**3 / 4**log_delta, m: a coefficient EvalMod
# sees; for REAL the slots' mean lands on the constant one) by 4 but doubles EvalMod's noise,
# which StC sums over the coefficients. Fewer slots leave less noise to sum and give larger
# coefficients, so they take more. Tuned per slot count on zero-mean amplitude-1 data; from 2**12 slots up, together
# with the exit below, on the level-conserving chain at output scale 2**30.
# An input with only q0 left must be at most 2 * q0 / 2**log_delta.
# Last, on a level-conserving chain (lcr_first_cts), EvalMod's exit scale in bits. The double angles there drop primes
# that differ from their scales (the profile's eval_mod_rows), so the cosine is aimed so that EvalMod ends at 2**exit.
# The StC then brings exit - log_delta bits down to the output scale: a higher exit keeps more precision in the double
# angles and leaves fewer bits to the StC's plaintexts.
# Tuned per slot count at output scale 2**30, between the best REAL and the best COMPLEX exit. None: the slot count
# has no such chain.
BOOT_PARAMS_PER_N_SLOTS = {
    5:  ((5,), 55, 9, None),
    6:  ((3, 3), 44, 8, None),
    7:  ((3, 4), 45, 8, None),
    8:  ((3, 5), 46, 7, None),
    9:  ((4, 5), 47, 7, None),
    10: ((3, 3, 4), 45, 7, None),
    11: ((3, 3, 5), 46, 6, None),
    12: ((3, 3, 3, 3), 45, 5, 61),
    13: ((3, 3, 3, 4), 46, 5, 61),
    14: ((3, 3, 4, 4), 47, 4, 59),
    15: ((3, 4, 4, 4), 47, 3, 58),
}


# The most terms the level-conserving first CtS level sums. A term is one diagonal of the first CtS factor, taken once
# per rotation of the SubSum trace in a sparse bootstrap.
LCR_MAX_TERMS = 192
# The most bits of log QP any key may have for 128-bit security under the secret key (hamming weight 1024), by ring
# dimension. The cheapest attack is the dual hybrid with a Meet-LWE guess (ePrint 2026/1060) that also tries the N
# rotations x^i s of the secret (ePrint 2026/279, 2026/366): in the MATZOV cost model it crosses 128 bits at 838 for
# 2**15 and at 1686 for 2**16, and each bound is 2 bits below that. 2**14 keeps the hamming-weight-192 limit, which is
# below the hamming-weight-1024 one.
MAX_LOG_QP_128 = {2 ** 14: 402, 2 ** 15: 836, 2 ** 16: 1683}
# MAX_LOG_QP_128 holds for a secret key of at least this hamming weight, and for a dense one (sk_hw 0).
MAX_LOG_QP_128_SK_HW = 1024
# A key switch's noise grows with its largest digit over the special primes' product P: every digit stays this many
# bits below the special primes it uses (a digit filled up to P costs the key switch several bits of precision).
DIGIT_HEADROOM_BITS = 8


@dataclass(frozen=True)
class BootPrecision:
    """How precise a bootstrap is, and the chain it needs for that.
    eval_mod_scale: the EvalMod prime size in bits, which is also q0's: EvalMod running at scale q0 makes the division
    by delta a free scale relabel. stc_scale: the StC prime size. per_n_slots: by log2(n_slots), the split, the CtS
    prime size, log_delta and the exit scale (BOOT_PARAMS_PER_N_SLOTS explains them); the profile bootstraps only these
    slot counts. On a level-conserving chain whose slot counts all have an exit scale, EvalMod runs on eval_mod_rows
    (the cosine's rows, then the double angles'), double angle i drops the first active prime of each row listed in
    double_angle_rows[i] (indices into the EvalMod rows followed by the StC rows), and the StC primes take
    exit_stc_scale bits. With double_angle_stc_bits, the first StC word holds a double-angle prime of that many bits
    before its StC prime.
    With base_host_bits, the base word holds a pipeline prime of that many bits before q0, so the pipeline's last
    level runs on one limb. Other chains have one eval_mod_scale row per EvalMod level, and with
    base_host_bits_without_exits their base word holds such a prime. With stc_primes, the StC section has that many
    primes rather than one per DFT level: a bootstrap that runs more levels after EvalMod than the StC's DFT levels (one
    with an activation and linear layers inside) takes them from the StC rows, then the pipeline's.
    lcr_min_special_bits: the level-conserving CtS keys need special primes P' of more than this many bits in all, and
    the backend gives them the fewest that reach it.
    Their key noise, about T N |m| q0 e / P' for T terms of plaintexts m at the CtS scale, must stay below the
    bootstrap's own error. sparse_secret_hw: the hamming weight of ModRaise's ephemeral secret (sparse-secret
    encapsulation: ModRaise switches q0 to that secret, raises the modulus, and switches back, so the wrap count |I|
    depends on it rather than on sk_hw)."""
    eval_mod_scale: int
    stc_scale: int
    per_n_slots: dict[int, tuple[tuple[int, ...], int, int, int | None]]
    lcr_min_special_bits: int
    eval_mod_rows: tuple[tuple[int, ...], ...]
    double_angle_rows: tuple[tuple[int, ...], ...]
    exit_stc_scale: int
    sparse_secret_hw: int
    double_angle_stc_bits: int | None = None
    base_host_bits: int | None = None
    base_host_bits_without_exits: int | None = None
    stc_primes: int | None = None


BOOT_PRECISIONS = {
    # The general-purpose bootstrap, about 18 to 21 bits. q0 = 53 bits is the smallest without accuracy loss. The
    # level-conserving keys' noise at N = 2**16, q0 = 2**53, 192 terms and plaintexts up to 2**60 is about 2**-42 with
    # three 61-bit special primes, well below the ModDown's rounding, but about 2**19 with two.
    # Its EvalMod rows on a level-conserving chain are one word fewer than one per level: the cosine's rows, then two
    # words for the three double angles, last so that every row dropped whole comes before the ones still active.
    # Double angle i squares its input and drops primes of d_i bits, so in bits its output scale s_i and its input's
    # satisfy s_(i-1) = (s_i + d_i) / 2, from s_3 = exit back to the cosine's output s_0. Its precision is the scale it
    # keeps, and each later double angle doubles its error. Double angle 1 keeps its input's scale when d_1 is about
    # s_0, some 46 bits, more than a word holds next to another double angle's prime, so it drops a prime of each word,
    # 20 and 29 bits; double angle 2 drops the first word's 42-bit prime, and double angle 3, whose error no later one
    # doubles, the second word's 33-bit one. Both are 62-bit words, the most a word may hold (WORD_LIMIT_BITS), so their
    # primes come from just below their powers of two. The StC words there hold two primes just below 2**31 (62-bit
    # rows) rather than 2**30, so the StC has room for the bits the higher EvalMod exit leaves it.
    "full": BootPrecision(eval_mod_scale=53, stc_scale=30, per_n_slots=BOOT_PARAMS_PER_N_SLOTS,
                          lcr_min_special_bits=170, eval_mod_rows=((53,),) * 5 + ((62, 42), (62, 33)),
                          double_angle_rows=((5, 6), (5,), (6,)), exit_stc_scale=31, sparse_secret_hw=32),
    # About 10 bits, for computations that tolerate it, at 2**12 to 2**14 slots: with a pipeline of two two-prime words,
    # a chain of 12 words, small enough for N = 2**15 at 128 bits with 4 special primes of 57 bits (3 digits), with one
    # DFT level fewer than "full" on each side. Its precision is the cosine's own rounding noise, which follows the
    # cosine's primes, so the cosine takes 37-bit primes, one word each, while q0 stays at 35 bits. The other primes
    # share words with primes dropped close to them, so that each word is gone soon after its first prime: the two
    # 31-bit CtS primes share one, double angles 1 and 3 share one (a 35-bit and a 23-bit prime, with double angle 2
    # dropped between them), double angle 2's 31-bit prime starts the first StC word, and the other two StC primes share
    # the second. The CtS primes are three bits narrower than the smallest that keeps the bootstrap at its error floor:
    # they and double angle 2's prime give up a little precision for the shorter chain. The double angles' noise is far
    # below the cosine's: with EvalMod's exit at 2**40, each keeps a scale of at least 2**31 after its rescale. The
    # ephemeral secret s~ has hamming weight h = 30. With b and a centered mod q0, every coefficient of b + a s~ is then
    # below (h + 1) q0 / 2 = (K - 1/2) q0 in magnitude, so the value EvalMod sees stays inside the cosine's domain even
    # for log_delta 1's largest messages, and ModRaise cannot fail. The sparse slot counts' last split component is
    # small, since the level-conserving first CtS level's terms are its diagonals times the trace rotations. The StC
    # primes are 26 bits, no narrower than a pipeline scale of 2**26, so that a pipeline can run its first ops on the
    # input's StC rows (input_holds_stc_rows). The level-conserving keys' noise with two special primes is far below
    # this bootstrap's error. Inputs need |x| <= 0.75 and a slot mean of at most about 0.1: with log_delta 1, the sine's
    # cubic error on the largest coefficient EvalMod sees, the mean, stays near this bootstrap's error. The base word
    # holds a 26-bit pipeline prime before q0, below the kernels' 2**62 together: a pipeline whose last word is that
    # prime alone runs its last level on one limb.
    "low": BootPrecision(eval_mod_scale=35, stc_scale=26, per_n_slots={
        12: ((5, 4, 3), 31, 1, 40),
        13: ((5, 4, 4), 31, 1, 40),
        14: ((4, 5, 5), 31, 1, 40),
    }, lcr_min_special_bits=100, eval_mod_rows=((37,),) * 5 + ((58, 23),), double_angle_rows=((5,), (6,), (5,)),
        exit_stc_scale=26, sparse_secret_hw=30, double_angle_stc_bits=31, base_host_bits=26),
    # For bootstraps with an activation and the next linear layers inside, after EvalMod (HomFusedBootstrap), at 2**12
    # to 2**14 slots and N = 2**15: a chain of 9 words, which keeps every key within the 128-bit bound with 5 special
    # primes of 57 bits. The activation's coefficients take EvalMod's inverse sine, so the sine's distortion costs no
    # precision, and log_delta is the smallest that keeps the sine invertible on inputs a little above 1 in magnitude: D
    # sin(2 pi m / D) / (2 pi) increases on |m| < D / 4, so D = 2**3 covers |m| < 2, where 2**2 stops at 1. No slot
    # count has an exit scale: EvalMod has one 31-bit prime per level, two to a word, and the fused bootstrap aims
    # EvalMod's end at its activation's first prime. So the exit layout's fields are unused. q0 has 31 bits too. The StC
    # section has 4 primes of 26 bits, the pipeline scale, rather than one per DFT level: with a pipeline word of two
    # 26-bit primes and the 26-bit prime the base word holds before q0, a fused bootstrap has 7 levels after EvalMod, a
    # degree-14 activation (4), S1 in two levels and one for the linear layers, and its output is on q0, the next
    # bootstrap's input. A fresh input that holds the StC rows (input_holds_stc_rows) has the same 7 levels, for a first
    # layer without a bootstrap. The CtS takes each split reversed, so its level-conserving first level has 2**3
    # diagonals times 4 trace rotations at 2**12 slots, 2**4 times 2 at 2**13 and 2**5 at 2**14: 32 terms each. Its
    # other two levels share one word of two 31-bit primes. The ephemeral secret and the level-conserving keys are the
    # "low" profile's.
    "nj": BootPrecision(eval_mod_scale=31, stc_scale=26, per_n_slots={
        12: ((4, 5, 3), 31, 3, None),
        13: ((4, 5, 4), 31, 3, None),
        14: ((4, 5, 5), 31, 3, None),
    }, lcr_min_special_bits=100, eval_mod_rows=(), double_angle_rows=(), exit_stc_scale=26, sparse_secret_hw=30,
        base_host_bits_without_exits=26, stc_primes=4),
}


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
    def for_slot_counts(cls, real_boot: bool, slim_boot: bool, slot_counts, n: int,
                        special_bits: int = 0, precision: str = "full") -> "BootstrappingParams":
        """The chain for bootstraps of these slot counts (each needs an entry in the precision's per_n_slots): as
        many CtS and StC levels as the deepest split, and CtS primes as wide as the widest need.
        A bootstrap with a shallower split skips the levels it does not use.

        A DFT level is one of the matrix factors that CtS and StC are each split into. A regular one consumes one
        prime.

        When every bootstrap can run its first CtS DFT level level-conserving, which consumes no prime, the chain gets
        one CtS prime fewer and lcr_first_cts is set. The pipeline has one chain, so one bootstrap that cannot is
        enough to keep the prime. The conditions are:
        - the special primes have more than the precision's lcr_min_special_bits bits in all (special_bits, which is
          0 under BV);
        - the chain has at least two DFT levels, so that one CtS prime remains;
        - every slot count's split has all of the chain's DFT levels: a bootstrap with fewer uses only part of a chain
          row, and the level-conserving level's keys are generated on whole rows;
        - every slot count's first CtS level has at most LCR_MAX_TERMS terms: 2**s diagonals for a first CtS factor of
          s stages, times the n / (2 n_slots) rotations of the SubSum trace, where n is the ring dimension."""
        slot_counts = list(slot_counts)
        entries = [cls._n_slots_entry(n_slots, precision) for n_slots in slot_counts]
        dft_levels = max(len(entry[0]) for entry in entries)
        cts_scale = max(entry[1] for entry in entries)
        params = cls(real_boot, slim_boot, dft_levels=dft_levels, cts_scale=cts_scale, precision=precision)
        if special_bits <= params.lcr_min_special_bits or dft_levels == 1:
            return params
        for n_slots in slot_counts:
            split = params.dft_split(n_slots)
            trace_rotations = n // (2 * n_slots)
            if len(split) < dft_levels or 2 ** split[-1] * trace_rotations > LCR_MAX_TERMS:
                return params
        return cls(real_boot, slim_boot, dft_levels=dft_levels, cts_scale=cts_scale, lcr_first_cts=True,
                   precision=precision)

    @staticmethod
    def _n_slots_entry(n_slots: int, precision: str):
        log_n_slots = n_slots.bit_length() - 1
        per_n_slots = BOOT_PRECISIONS[precision].per_n_slots
        if log_n_slots not in per_n_slots:
            raise ValueError(f"no {precision!r}-precision bootstrap parameters for {n_slots} slots")
        return per_n_slots[log_n_slots]

    def dft_split(self, n_slots: int) -> tuple[int, ...]:
        """The StC split (component sizes, stage 0 first; CtS takes it reversed) of a bootstrap of n_slots slots.
        Its precision's split, which the chain must fit: as many levels and CtS primes as wide (for_slot_counts
        with n_slots among its slot counts does). SLIM: equal parts over all the chain's levels, since its StC runs on
        the input's own primes."""
        n_levels = self.dft_levels
        if not self.slim_boot:
            split, cts_bits = self._n_slots_entry(n_slots, self.precision)[:2]
            if len(split) > n_levels or cts_bits > self.cts_scale:
                # fewer levels than the split would mean far more diagonals per DFT factor, and a CtS prime
                # narrower than the split needs loses precision
                raise ValueError(
                    f"the bootstrap chain ({n_levels} DFT levels, {self.cts_scale}-bit CtS primes) does not fit the "
                    f"{n_slots}-slot bootstrap's split {split} ({cts_bits}-bit CtS primes): build it with "
                    f"for_slot_counts including {n_slots}")
            return tuple(split)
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
        else its slot count's (fewer slots take more)."""
        if self.slim_boot:
            return BOOT_CONFIGURATION['log_delta_slim']
        return self._n_slots_entry(n_slots, self.precision)[2]

    def exit_scale_for(self, n_slots: int) -> int | None:
        """EvalMod's exit scale, in bits, of a bootstrap of n_slots slots on a chain that runs EvalMod on the profile's
        eval_mod_rows; None on the other chains, where EvalMod ends at its own scale."""
        if self.double_angle_rows is None:
            return None
        return self._n_slots_entry(n_slots, self.precision)[3]

    def __init__(self, real_boot: bool, slim_boot: bool, dft_levels: int, cts_scale: int,
                 lcr_first_cts: bool = False, precision: str = "full") -> None:
        """real_boot: the slots hold real values, so one EvalMod over the real part does
        (complex slots take two, on the real and imaginary parts); two or more real ciphertexts
        go through in pairs, as the two parts of one complex ciphertext. slim_boot: StC first,
        at the bottom of the chain, then ModRaise, CtS and EvalMod. dft_levels, cts_scale:
        the CtS and StC level count and the CtS prime size; for_slot_counts picks them.
        lcr_first_cts: the first CtS level is level-conserving, so it consumes no prime and the chain has one CtS
        prime fewer; for_slot_counts picks it. precision: the BOOT_PRECISIONS profile."""
        for name, value in (("dft_levels", dft_levels), ("cts_scale", cts_scale)):
            if not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"the bootstrap chain needs {name}, an int >= 1; got {value!r}. A pipeline's serialize sets it "
                    f"(HomParams.to_dict records it); for params built directly, for_slot_counts with the slot counts "
                    f"they bootstrap gives it.")
        self.real_boot = real_boot
        self.slim_boot = slim_boot
        self.precision = precision
        profile = BOOT_PRECISIONS[precision]
        self.stc_scale = profile.stc_scale
        self.eval_mod_scale = profile.eval_mod_scale
        self.lcr_min_special_bits = profile.lcr_min_special_bits
        self.cts_scale = cts_scale
        self.n_double_angle = BOOT_CONFIGURATION['n_double_angle']
        self.subsum_max_stage_size = BOOT_CONFIGURATION['subsum_max_stage_size']
        self.baby_giant_ratio = BOOT_CONFIGURATION['baby_giant_ratio']
        self.arcsine_correction = BOOT_CONFIGURATION['n_arcsine_levels'] > 0

        self.dft_levels = dft_levels
        self.lcr_first_cts = lcr_first_cts
        self.n_cosine_levels = BOOT_CONFIGURATION['n_cosine_levels']
        self.n_arcsine_levels = BOOT_CONFIGURATION['n_arcsine_levels']
        self.cts_q_list_precision = self.get_q_list_precision(self.cts_scale, self.dft_levels - self.lcr_first_cts)
        # The profile's EvalMod rows need every slot count's exit scale. A chain's DFT level count is its slot counts'
        # split length; the chains of a level count whose splits lack exits keep one EvalMod row per level.
        if self.lcr_first_cts and not self.slim_boot and all(
                entry[3] is not None for entry in profile.per_n_slots.values() if len(entry[0]) == dft_levels):
            self.stc_scale = profile.exit_stc_scale
            self.eval_mod_q_list_precision = profile.eval_mod_rows
            self.double_angle_rows = profile.double_angle_rows
        else:
            self.eval_mod_q_list_precision = self.get_q_list_precision(self.eval_mod_scale, self.n_cosine_levels + self.n_double_angle + self.n_arcsine_levels)
            self.double_angle_rows = None
        stc_primes = self.dft_levels if profile.stc_primes is None else profile.stc_primes
        self.stc_q_list_precision = self.get_q_list_precision(self.stc_scale, stc_primes)
        # the number of double-angle primes at the start of the first StC word
        self.double_angle_stc_primes = 0
        if self.double_angle_rows is not None and profile.double_angle_stc_bits is not None:
            self.stc_q_list_precision = ((profile.double_angle_stc_bits + self.stc_scale, self.stc_scale),) \
                + self.get_q_list_precision(self.stc_scale, stc_primes - 1)
            self.double_angle_stc_primes = 1
        self.k = BOOT_CONFIGURATION['k']
        self.sparse_secret_hw = profile.sparse_secret_hw
        self.q_list_precision = self.cts_q_list_precision +  self.eval_mod_q_list_precision + self.stc_q_list_precision
        # q0, the ModRaise base modulus, has the EvalMod prime size
        self.q_base_precision = self.eval_mod_scale
        # The base word: q0, or a hosted pipeline prime and q0. The hosted prime comes first, so a pipeline rescale
        # drops it and leaves q0.
        self.base_row_precision = (self.q_base_precision,)
        host_bits = (profile.base_host_bits if self.double_angle_rows is not None
                     else profile.base_host_bits_without_exits)
        if host_bits is not None:
            self.base_row_precision = (host_bits + self.q_base_precision, self.q_base_precision)
        # The tree evaluates degree d in ceil(log2(d + 1)) levels: n levels fit degree 2^n - 1.
        # The cosine is even (in y = x - 1/(4K), evaluated through z = T_2(y)), so its top degree is 2^n - 2.
        # Degree 2^n - 8 (24 at 5 levels) takes the same levels with fewer ciphertext products.
        self.cosine_deg = 2 ** self.n_cosine_levels - 8
        self.arcsine_deg = 2 ** self.n_arcsine_levels - 1   # 0 without an arcsine
