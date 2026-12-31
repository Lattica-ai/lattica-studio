"""See `params/README.md` for usage details."""

import json
import os
from typing import Counter, Sequence

import torch


def unflatten_rows_cols(a: Sequence[int], num_cols_per_row: Sequence[int]) -> Sequence[tuple[int]]:
    res = []
    idx = 0
    for col_len in num_cols_per_row:
        res.append(list(a[idx:idx + col_len]))
        idx += col_len
    return res

# The kernels keep every modulus below 2**62, so a row holds at most 62 bits, and the primes of a 62-bit row come from
# just below their powers of two (good_primes_below.json) rather than just above them (good_primes_above.json).
WORD_LIMIT_BITS = 62


def get_primes_from_precisions_list(full_q_list_precision):
    """
        Create a tensor full_q_list with the same shape as full_q_list_precision,
        where each entry is a unique 'good prime' drawn from the JSON pool that
        matches its bit-length (precision value). Raises if any bucket runs out.
        """
    precisions = []   # (bits, below): a prime of about 2**bits, from below 2**bits for a row at the word limit
    # Verify precision is decreasing in each column
    for row in full_q_list_precision:
        row = torch.tensor(row)
        diffs = row[:-1] - row[1:]
        if not (diffs > 0).all():
            raise ValueError("Precision values must be strictly decreasing in each column.")
        if int(row[0]) > WORD_LIMIT_BITS:
            raise ValueError(f"A row holds at most {WORD_LIMIT_BITS} bits; got {tuple(row.tolist())}.")
        relative_precisions_needed = diffs.tolist() + [int(row[-1])]
        below = int(row[0]) == WORD_LIMIT_BITS
        # The small factors in the packed EvalMod rows are available only
        # in the below pool. Keep the usual choice for all larger primes.
        precisions += [(int(p), below or int(p) < 26) for p in relative_precisions_needed]

    # Load pools: {"8": [...], "9": [...], ...}, keyed (bits, below); copy the lists so we can pop from them
    pools: dict[tuple[int, bool], list[int]] = {}
    for name, below in (("good_primes_above.json", False), ("good_primes_below.json", True)):
        with open(f"{os.path.dirname(os.path.abspath(__file__))}/{name}", "r", encoding="utf-8") as f:
            pools.update({(int(k), below): list(v) for k, v in json.load(f).items()})

    # Validate precisions exist in pools
    needed_counts = Counter(precisions)
    unknown = [p for p in needed_counts if p not in pools]
    if unknown:
        raise ValueError(f"No primes available for precisions (bits, below 2**bits): {sorted(unknown)}")

    # Ensure enough primes per bit bucket
    shortages = {p: (needed_counts[p], len(pools[p])) for p in needed_counts if needed_counts[p] > len(pools[p])}
    if shortages:
        msg = ", ".join(f"{bits}-bit{' (below)' if below else ''} need {need} but have {have}"
                        for (bits, below), (need, have) in shortages.items())
        raise RuntimeError(f"Insufficient primes: {msg}")

    # Each pool starts with the prime closest to 2**bits (good_primes_above.json ascends, good_primes_below.json
    # descends). Popping keeps the primes unique.
    assigned = []
    for p in precisions:
        prime = pools[p].pop(0)
        assigned.append(prime)

    # Pack back to same shape
    factors_per_row = unflatten_rows_cols(
        assigned, tuple(len(r) for r in full_q_list_precision))

    return factors_per_row

