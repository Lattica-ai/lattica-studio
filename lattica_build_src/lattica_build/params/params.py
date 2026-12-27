"""See `params/README.md` for usage details."""

import enum
from numbers import Real
from dataclasses import dataclass
from typing import Any, Sequence, Tuple, Union

from lattica_build.params.bootstrapping_params import (
    BootstrappingParams, DEFAULT_LOW_ACCURACY_GRID, LOW_ACCURACY_SPECIAL_BITS,
    validate_bootstrap_ring, validate_low_accuracy_special_primes,
)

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
    full_q_list_precision: QListNorm | None = None
    pt_scale: int
    err_std: float = 3.19
    sk_hw: int = 0
    bv_gadget_bits: int = 4
    num_special_primes: int = 0
    decomposition_type: Union[DecompositionType, str] = DecompositionType.HYBRID
    # With a bootstrap: fresh ciphertexts hold this many pipeline rows, counted from the bottom of the chain (the
    # last pipeline rows), plus the bootstrap base. None: all the pipeline rows.
    num_init_rows: int | None = None
    # Bootstrapping: StC first (slim) or last. Slot types come from the pipeline trace.
    slim_boot: bool = False
    # Use the standalone, roughly 10-bit CtS-first bootstrap at N=32768.
    low_accuracy_boot: bool = False
    n_slots: int | None = None

    @property
    def internal_n(self) -> int:
        return self.n // 2

    @property
    def bootstrapping(self) -> bool:
        return self.boot_params is not None

    def __post_init__(self) -> None:
        if not isinstance(self.low_accuracy_boot, bool):
            raise ValueError("low_accuracy_boot must be a bool")
        self.auto_special_primes = self.low_accuracy_boot and self.num_special_primes == 0
        if self.low_accuracy_boot:
            validate_bootstrap_ring(self.n, True)
            if self.full_q_list_precision is None:
                self.full_q_list_precision = DEFAULT_LOW_ACCURACY_GRID
            if self.auto_special_primes:
                self.num_special_primes = len(LOW_ACCURACY_SPECIAL_BITS)
            if self.sk_hw == 0:
                self.sk_hw = 1024
        elif self.full_q_list_precision is None:
            raise ValueError("full_q_list_precision is required unless low_accuracy_boot=True")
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
            self._set_special_primes(self.num_special_primes)
        else:
            if not isinstance(self.bv_gadget_bits, int) or self.bv_gadget_bits < 1:
                raise ValueError(f"bv_gadget_bits must be an int >= 1; got {self.bv_gadget_bits!r}.")
            self.g_base_bits = self.bv_gadget_bits
            self.ghs_keyswtich_scale_precision = None

        if not isinstance(self.sk_hw, int) or self.sk_hw < 0:
            raise ValueError(f"sk_hw must be an int >= 0; got {self.sk_hw!r}.")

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

        # Left out, n_slots is the full ring the input is encrypted in: serialize sets it again, as only the pipeline
        # tells whether that is this ring or the small one of a ring switch
        self.n_slots_is_default = self.n_slots is None
        self.n_slots = resolve_n_slots(self.n_slots, self.internal_n)

        if not (self.num_init_rows is None or (isinstance(self.num_init_rows, int)
                                               and 0 <= self.num_init_rows <= len(self.full_q_list_precision))):
            raise ValueError(f"num_init_rows must be None or an int from 0 to the {len(self.full_q_list_precision)} "
                             f"pipeline rows; got {self.num_init_rows!r}.")
        if not isinstance(self.slim_boot, bool):
            raise ValueError(f"slim_boot must be a bool; got {self.slim_boot!r}.")

    def _set_special_primes(self, count: int):
        if self.low_accuracy_boot and not 2 <= count <= len(LOW_ACCURACY_SPECIAL_BITS):
            raise ValueError("low_accuracy_boot requires two to four special primes")
        self.num_special_primes = count
        self.ghs_keyswtich_scale_precision = (
            LOW_ACCURACY_SPECIAL_BITS[:count] if self.low_accuracy_boot else (61,) * count)
        self.g_base_bits = sum(self.ghs_keyswtich_scale_precision)

    def to_dict(self) -> dict[str, Any]:
        return {
            "full_q_list_precision": self.full_q_list_precision,
            "n": self.n,
            "err_std": self.err_std,
            "sk_hw": self.sk_hw,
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
            "slim_boot": self.slim_boot,
            **({"low_accuracy_boot": True} if self.low_accuracy_boot else {}),
            "n_slots": self.n_slots,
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

        if d.get("low_accuracy_boot", False):
            widths = d.get("ghs_keyswtich_scale_precision")
            validate_low_accuracy_special_primes(widths, d.pop("g_base_bits", None))
            d["num_special_primes"] = len(widths)
        elif "g_base_bits" in d:
            if d["decomposition_type"]==DecompositionType.BV:
                d["bv_gadget_bits"] = d.pop("g_base_bits")
            else:
                d["num_special_primes"] = d.pop("g_base_bits") // 61
        d.pop("ghs_keyswtich_scale_precision", None)

        if bootstrapping:
            validate_bootstrap_ring(d["n"], d.get("low_accuracy_boot", False))
        params = cls(**d)
        if bootstrapping:
            params.boot_params = BootstrappingParams(
                params.slim_boot, dft_levels=boot_dft_levels, cts_scale=boot_cts_scale,
                low_accuracy=params.low_accuracy_boot, lcr_first_cts=boot_lcr_first_cts)
        if ring_switch_params is not None:
            params.ring_switch_params = cls.from_dict(ring_switch_params)
        params.consumption_order = consumption_order
        return params
