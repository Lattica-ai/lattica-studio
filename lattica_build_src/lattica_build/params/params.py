"""See `params/README.md` for usage details."""

import enum
from numbers import Real
from dataclasses import dataclass
from typing import Any, Sequence, Tuple, Union

from lattica_build.params.bootstrapping_params import (BOOT_PRECISIONS, DIGIT_HEADROOM_BITS, MAX_LOG_QP,
                                                       BootstrappingParams)

QListNorm = Tuple[Tuple[int, ...], ...]
QListInput = Sequence[Sequence[int]]
GHSInput = Sequence[int]


class DecompositionType(enum.StrEnum):
    BV = enum.auto()
    HYBRID = enum.auto()

def _is_power_of_two(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def resolve_n_slots(n_slots: int | None, internal_n: int) -> int:
    """n_slots checked, None as the full ring (internal_n)."""
    if n_slots is None:
        return internal_n
    if not (isinstance(n_slots, int) and _is_power_of_two(n_slots)):
        raise ValueError(f"n_slots must be None or a positive power of two; got {n_slots!r}.")
    if n_slots > internal_n:
        raise ValueError(f"n_slots={n_slots} is larger than the {internal_n} available slots.")
    return n_slots


@dataclass(kw_only=True)
class HomParams:
    n: int
    full_q_list_precision: QListNorm
    pt_scale: int
    err_std: float = 3.19
    sk_hw: int = 0
    # The security level in bits: the chain's special primes and the keys are sized to that level's MAX_LOG_QP bound.
    security_bits: int = 128
    bv_gadget_bits: int = 4
    num_special_primes: int = 0
    # HYBRID: the special primes' size in bits
    special_prime_bits: int = 61
    decomposition_type: Union[DecompositionType, str] = DecompositionType.HYBRID
    # With a bootstrap: fresh ciphertexts hold this many pipeline rows, counted from the bottom of the chain (the
    # last pipeline rows), plus the bootstrap base. None: all the pipeline rows.
    num_init_rows: int | None = None
    # Bootstrapping: real slots (one EvalMod) or complex; StC first (slim) or last.
    real_boot: bool = True
    slim_boot: bool = False
    n_slots: int | None = None
    # Bootstrapping: the BOOT_PRECISIONS profile, which sets the bootstrap's precision and chain.
    boot_precision: str = "full"

    @property
    def internal_n(self) -> int:
        return self.n // 2

    @property
    def bootstrapping(self) -> bool:
        return self.boot_params is not None

    def __post_init__(self) -> None:
        self.boot_params = None
        self.ring_switch_params = None
        # the pipeline rows in the order the pipeline consumes them, set by serialize from the level tracing
        self.consumption_order: tuple[int, ...] | None = None
        self.full_q_list_precision = tuple(tuple(row) for row in self.full_q_list_precision)

        if not isinstance(self.n, int) or not _is_power_of_two(self.n):
            raise ValueError(f"n must be a positive power of two; got {self.n!r}.")
        
        if not isinstance(self.err_std, Real) or self.err_std < 0:
            raise ValueError(f"err_std must be a non-negative number; got {self.err_std!r}.")

        if not isinstance(self.num_special_primes, int) or self.num_special_primes < 0:
            raise ValueError(f"num_special_primes must be an int >= 0; got {self.num_special_primes!r}.")

        if self.decomposition_type == DecompositionType.BV and self.num_special_primes > 0:
            raise ValueError(
                "num_special_primes must be 0 when using BV decomposition; "
                f"got {self.num_special_primes}"
            )
        
        if self.decomposition_type == DecompositionType.HYBRID: 
            if self.num_special_primes == 0:
                raise ValueError(
                    "num_special_primes must be greater than 0 when using HYBRID decomposition; "
                    f"got {self.num_special_primes}"
                )
            if not isinstance(self.special_prime_bits, int) or not 26 <= self.special_prime_bits <= 61:
                raise ValueError(f"special_prime_bits must be an int from 26 to 61; got {self.special_prime_bits!r}.")
            self.ghs_keyswtich_scale_precision = (self.special_prime_bits,) * self.num_special_primes
            # The digits' capacity is DIGIT_HEADROOM_BITS below the special primes' product, but a digit holds at
            # least one prime: a row (a, b, c) has primes of a - b, b - c and c bits.
            largest_prime_bits = max(
                max(a - b for a, b in zip(row, (*row[1:], 0))) for row in self.full_q_list_precision)
            self.g_base_bits = max(self.special_prime_bits * self.num_special_primes - DIGIT_HEADROOM_BITS,
                                   largest_prime_bits)
        else:
            if not isinstance(self.bv_gadget_bits, int) or self.bv_gadget_bits < 1:
                raise ValueError(f"bv_gadget_bits must be an int >= 1; got {self.bv_gadget_bits!r}.")
            self.g_base_bits = self.bv_gadget_bits
            self.ghs_keyswtich_scale_precision = None

        if not isinstance(self.sk_hw, int) or self.sk_hw < 0:
            raise ValueError(f"sk_hw must be an int >= 0; got {self.sk_hw!r}.")
        if self.security_bits not in MAX_LOG_QP:
            raise ValueError(f"security_bits must be one of {sorted(MAX_LOG_QP)}; got {self.security_bits!r}.")

        if isinstance(self.decomposition_type, DecompositionType):
            pass  # already valid
        elif isinstance(self.decomposition_type, str):
            try:
                self.decomposition_type = DecompositionType(self.decomposition_type)
            except KeyError as e:
                raise ValueError(f"Invalid decomposition_type string: {self.decomposition_type}") from e
        else:
            raise TypeError(
                f"decomposition_type must be DecompositionType or valid str, got {type(self.decomposition_type).__name__}"
            )

        if not isinstance(self.pt_scale, int) or self.pt_scale < 1:
            raise ValueError(f"pt_scale must be an int >= 1; got {self.pt_scale!r}.")

        self.n_slots = resolve_n_slots(self.n_slots, self.internal_n)

        if not (self.num_init_rows is None or (isinstance(self.num_init_rows, int)
                                               and 0 <= self.num_init_rows <= len(self.full_q_list_precision))):
            raise ValueError(f"num_init_rows must be None or an int from 0 to the {len(self.full_q_list_precision)} "
                             f"pipeline rows; got {self.num_init_rows!r}.")
        for name in ("real_boot", "slim_boot"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool; got {getattr(self, name)!r}.")
        if self.boot_precision not in BOOT_PRECISIONS:
            raise ValueError(f"boot_precision must be one of {sorted(BOOT_PRECISIONS)}; got {self.boot_precision!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "full_q_list_precision": self.full_q_list_precision,
            "n": self.n,
            "err_std": self.err_std,
            "sk_hw": self.sk_hw,
            "security_bits": self.security_bits,
            "g_base_bits": self.g_base_bits,
            "ghs_keyswtich_scale_precision": self.ghs_keyswtich_scale_precision or (),
            "decomposition_type": self.decomposition_type,
            "ring_switch_params": (
                self.ring_switch_params.to_dict()
                if self.ring_switch_params is not None else None
            ),
            "pt_scale": self.pt_scale,
            "bootstrapping": self.bootstrapping,
            "num_init_rows": self.num_init_rows,
            "real_boot": self.real_boot,
            "slim_boot": self.slim_boot,
            "n_slots": self.n_slots,
            "boot_precision": self.boot_precision,
            "consumption_order": self.consumption_order,
            # the chain BootstrappingParams.for_slot_counts chose, so from_dict rebuilds it
            "boot_dft_levels": self.boot_params.dft_levels if self.boot_params is not None else None,
            "boot_cts_scale": self.boot_params.cts_scale if self.boot_params is not None else None,
            "boot_lcr_first_cts": self.boot_params.lcr_first_cts if self.boot_params is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HomParams":
        d = d.copy() # Avoid modifying the original dict

        ring_switch_params = d.pop("ring_switch_params", None)
        bootstrapping = d.pop("bootstrapping", False)
        boot_dft_levels = d.pop("boot_dft_levels", None)
        boot_cts_scale = d.pop("boot_cts_scale", None)
        boot_lcr_first_cts = d.pop("boot_lcr_first_cts", False)
        consumption_order = d.pop("consumption_order", None)

        special_primes = d.pop("ghs_keyswtich_scale_precision", None)
        if "g_base_bits" in d:
            if d["decomposition_type"]==DecompositionType.BV:
                d["bv_gadget_bits"] = d.pop("g_base_bits")
            else:
                d.pop("g_base_bits")
                d["num_special_primes"], d["special_prime_bits"] = len(special_primes), special_primes[0]

        params = cls(**d)
        if bootstrapping:
            params.boot_params = BootstrappingParams(
                params.real_boot, params.slim_boot, dft_levels=boot_dft_levels, cts_scale=boot_cts_scale,
                lcr_first_cts=boot_lcr_first_cts, precision=params.boot_precision)
        if ring_switch_params is not None:
            params.ring_switch_params = cls.from_dict(ring_switch_params)
        params.consumption_order = consumption_order
        return params
