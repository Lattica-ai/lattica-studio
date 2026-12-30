# FHE Operators

This folder contains FHE lifecycle operators that change ciphertext state (levels/ring/packing).

## What is here

| Operator | Description |
| --- | --- |
| `Bootstrap` | base bootstrap op (`OP_TYPE = HomOpType.Bootstrap`) |
| `HomModSwitch` | base modulus-switch op (`OP_TYPE = HomOpType.ModSwitch`) |
| `HomRingSwitch` | base ring-switch op (`OP_TYPE = HomOpType.RingSwitch`) |
| `HomFusedSlotsToCoefs` | a bootstrap's SlotsToCoefs with the next linear layers inside, on an `NjLayout` map's values (`OP_TYPE = HomOpType.FusedSlotsToCoefs`) |
| `HomFusedBootstrap` | a bootstrap of a coefficient-encoded `NjLayout` map with an activation and the next linear layers inside (`OP_TYPE = HomOpType.FusedBootstrap`) |

## Operational intent

- `Bootstrap()` restores levels and preserves the incoming scale by default.
  On the [fast six-level grid](../../params/README.md#fast-six-level-profile-and-input-scale),
  the maximum input scale without a rescale is `2**32`. Higher inputs need
  a spare prime. `target_output_scale` controls the output only.
- `HomModSwitch` drops selected rows/columns from the active modulus chain and updates scale accordingly.
- `HomRingSwitch` changes packing/ring context and refreshes level state with an optional target output scale.
- `HomFusedBootstrap` runs a per-channel activation after EvalMod, then `HomFusedSlotsToCoefs`'s tails: convolutions
  or per-channel scales of the activation's map, each output coefficient-encoded for the next bootstrap. The
  activation's coefficients take EvalMod's output, a sine of the value, so they hold the inverse sine. On a dense
  `NjLayout` map the bootstrap keeps the slots' real parts, the tails read the map in the slices of their output
  maps, and a convolution tail reads past a row's end into the next row of the slice's sub-image; with
  `padded_tails` the tails read the map in the padded layout instead. With `guard_free` the tails read a dense map
  without the pixels that their convolutions move past a slice's end (`NjLayout.guard_pixels`), so the output has no
  guard and the input may hold two maps, `a + i b`; `HomFusedBootstrap` takes two such maps with `pairs` and returns
  each one's output on a new first axis.
  A convolution tail with `"s1_basis": True` outputs its map's slices evaluated at S1's points instead, one value
  per slot, for ops that work on those values; `levels_after` is the number of levels the bootstrap keeps for the
  ops after it.

## Shape and scale notes

- `HomRingSwitch` leaves the shape unchanged.
- `Bootstrap`/`HomRingSwitch` use refreshed level state from bootstrap tracing.
- `HomModSwitch` consumes level by dropping primes and scales down by dropped-prime product.
- `HomFusedSlotsToCoefs` and `HomFusedBootstrap` return one tail's coefficient-encoded map as `(n_out,)`, several
  stacked as `(n_tails, n_out)`; a `HomFusedBootstrap` without tails returns the activation's values. The tails take
  one level per S1 level plus one, from the bootstrap's StC rows and then the pipeline's, and land on
  `target_output_scale`.

