"""See `params/README.md` for usage details."""

import enum
from dataclasses import dataclass
from typing import Any, Sequence, Tuple, Union

from lattica_build.params.bootstrapping_params import BootstrappingParams

QListNorm = Tuple[Tuple[int, ...], ...]
QListInput = Sequence[Sequence[int]]
GHSInput = Sequence[int]


class DecompositionType(enum.StrEnum):
    BV = enum.auto()
    HYBRID = enum.auto()

def _is_power_of_two(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


# The standard deviation of the encryption error. Each preset's max_log_qp is computed for it.
ERR_STD = 3.2


class SecurityPreset(enum.Enum):
    """The rings a model can use. Each has 128-bit security with errors of standard deviation ERR_STD.

    A preset holds log_n (the ring dimension is 2**log_n), sk_hw (the hamming weight of the secret key, 0 for a
    dense one) and max_log_qp, the most bits of QP a key or a ciphertext may have: the primes of a level together
    with the special primes of its switch key. A prime counts as its bit size rounded to the nearest integer."""
    N11_DENSE = (11, 0, 53)
    N12_DENSE = (12, 0, 106)
    N13_DENSE = (13, 0, 214)
    N14_DENSE = (14, 0, 430)
    N15_DENSE = (15, 0, 868)
    N15_HW1024 = (15, 1024, 851)
    N15_HW192 = (15, 192, 736)
    N16_DENSE = (16, 0, 1749)
    N16_HW1024 = (16, 1024, 1707)
    N16_HW192 = (16, 192, 1475)

    def __init__(self, log_n: int, sk_hw: int, max_log_qp: int):
        self.log_n = log_n
        self.sk_hw = sk_hw
        self.max_log_qp = max_log_qp


@dataclass(frozen=True, kw_only=True)
class InsecureRing:
    """A ring outside the presets, with NO security guarantee. It is for tests on toy rings only: it takes a
    preset's place in HomParams with any log_n, sk_hw and max_log_qp."""
    log_n: int
    sk_hw: int = 0
    max_log_qp: int

    def __post_init__(self) -> None:
        if not isinstance(self.log_n, int) or self.log_n < 1:
            raise ValueError(f"log_n must be an int >= 1; got {self.log_n!r}.")
        if not isinstance(self.sk_hw, int) or self.sk_hw < 0:
            raise ValueError(f"sk_hw must be an int >= 0; got {self.sk_hw!r}.")
        if not isinstance(self.max_log_qp, int) or self.max_log_qp < 1:
            raise ValueError(f"max_log_qp must be an int >= 1; got {self.max_log_qp!r}.")


def dense_ring(preset: Union[SecurityPreset, InsecureRing], log_n: int) -> Union[SecurityPreset, InsecureRing]:
    """The ring of dimension 2**log_n with a dense secret key that goes with preset: the preset of that ring, or
    with an InsecureRing another one with its bound."""
    if isinstance(preset, InsecureRing):
        return InsecureRing(log_n=log_n, max_log_qp=preset.max_log_qp)
    for candidate in SecurityPreset:
        if (candidate.log_n, candidate.sk_hw) == (log_n, 0):
            return candidate
    raise ValueError(f"No preset has a ring of dimension 2**{log_n} with a dense secret key.")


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
    # The ring, the secret key's hamming weight and the bound on QP: n, sk_hw and max_log_qp read them.
    preset: Union[SecurityPreset, InsecureRing]
    full_q_list_precision: QListNorm
    pt_scale: int
    bv_gadget_bits: int = 4
    decomposition_type: Union[DecompositionType, str] = DecompositionType.HYBRID
    # With a bootstrap: fresh ciphertexts hold this many pipeline rows, counted from the bottom of the chain (the
    # last pipeline rows), plus the bootstrap base. None: all the pipeline rows.
    num_init_rows: int | None = None
    # Bootstrapping: StC first (slim) or last. Slot types come from the pipeline trace.
    slim_boot: bool = False
    n_slots: int | None = None

    @property
    def n(self) -> int:
        return 2 ** self.preset.log_n

    @property
    def sk_hw(self) -> int:
        return self.preset.sk_hw

    @property
    def max_log_qp(self) -> int:
        return self.preset.max_log_qp

    @property
    def err_std(self) -> float:
        return ERR_STD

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

        if not isinstance(self.preset, (SecurityPreset, InsecureRing)):
            raise ValueError(f"preset must be a SecurityPreset; got {self.preset!r}.")

        if not isinstance(self.bv_gadget_bits, int) or self.bv_gadget_bits < 1:
            raise ValueError(f"bv_gadget_bits must be an int >= 1; got {self.bv_gadget_bits!r}.")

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "full_q_list_precision": self.full_q_list_precision,
            "n": self.n,
            "err_std": self.err_std,
            "sk_hw": self.sk_hw,
            "bv_gadget_bits": self.bv_gadget_bits,
            "decomposition_type": self.decomposition_type,
            "max_log_qp": self.max_log_qp,
            "ring_switch_params": (
                self.ring_switch_params.to_dict()
                if self.ring_switch_params is not None else None
            ),
            "pt_scale": self.pt_scale,
            "bootstrapping": self.bootstrapping,
            "num_init_rows": self.num_init_rows,
            "slim_boot": self.slim_boot,
            "n_slots": self.n_slots,
            "consumption_order": self.consumption_order,
            # the chain BootstrappingParams.for_slot_counts chose
            "boot_dft_levels": self.boot_params.dft_levels if self.boot_params is not None else None,
            "boot_cts_scale": self.boot_params.cts_scale if self.boot_params is not None else None,
            "boot_lcr_first_cts": self.boot_params.lcr_first_cts if self.boot_params is not None else None,
        }
