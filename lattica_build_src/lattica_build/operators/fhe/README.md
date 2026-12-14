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

- `Bootstrap` refreshes ciphertext level budget and can optionally force a target output scale.
- `HomModSwitch` drops selected rows/columns from the active modulus chain and updates scale accordingly.
- `HomRingSwitch` changes packing/ring context and refreshes level state.
- `HomFusedBootstrap` runs a per-channel activation after EvalMod, then `HomFusedSlotsToCoefs`'s tails: convolutions
  or per-channel scales of the activation's map, each output coefficient-encoded for the next bootstrap. The
  activation's coefficients take EvalMod's output, a sine of the value, so they hold the inverse sine. On a dense
  `NjLayout` map the bootstrap keeps the slots' real parts, the tails read the map in the slices of their output
  maps, and a convolution tail reads past a row's end into the next row of the slice's sub-image; with
  `padded_tails` the tails read the map in the padded layout instead.

## Shape and scale notes

- `HomRingSwitch` leaves the shape unchanged.
- `Bootstrap`/`HomRingSwitch` use refreshed level state from bootstrap tracing.
- `HomModSwitch` consumes level by dropping primes and scales down by dropped-prime product.
- `HomFusedSlotsToCoefs` and `HomFusedBootstrap` return one tail's coefficient-encoded map as `(n_out,)`, several
  stacked as `(n_tails, n_out)`; a `HomFusedBootstrap` without tails returns the activation's values: `(n,)` when they fit the ring's slots, and a
  padded map that fills them twice as its two parts `(2, n)`. The tails take
  one level per S1 level plus one, from the bootstrap's StC rows and then the pipeline's, and land on
  `target_output_scale`.

