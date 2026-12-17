# Slot Operators

This folder contains operations that act on ciphertext slot structure and slot-wise aggregations.

## At a glance

| Operator | Operational intent                                                                                                                                             |
| --- |----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `HomConj` | Conjugates every slot with one key switch. |
| `HomAddConj` | Computes `x + conj(x) = 2 * Re(x)` with one key switch and produces real slots at the input scale. |
| `HomCombineRealImag` | Packs the two halves of an axis into one, as the real and imaginary parts: `[x, y] -> x + i * y`. The axis is the first with more than one entry, and must not be the slot axis. Of `m` entries it keeps `ceil(m/2)`, or goes when that is 1; with an odd `m` the last one of the first half stays real. Linear ops with real constants (a convolution, a rotation sum) then run on both halves for the price of one. |
| `HomSplitRealImag` | Takes a complex value apart: `z -> [2 * Re(z), 2 * Im(z)]` on a new first axis. |
| `HomExpand` | Assumes an input pattern of length `k` repeated `internal_n // k` times. Produces one ciphertext output per value of the pattern (padding excluded), each carrying the same value across all slots. |
| `HomPeriodicExtend` | Lengthens the slot axis to `length` values by repeating its period. Changes only the traced shape: a mask (`HomConstMul`) and a sum over another axis (`HomAxisSum`) then gather short vectors from several ciphertexts into one. |
| `HomRotateSum` | Applies configured rotations and either sums rotated views or returns stacked rotated outputs, depending on operator configuration.                            |
| `HomRotateSumElementwise` | Rotates each ciphertext on `elements_axis` by its corresponding offset along the traced slot axis and sums the elements axis. No implicit identity is added. |
| `HomRunningSum` | Performs staged cumulative aggregation over consecutive `k` elements, simultaneously across all `n_slots // k` groups (columns) of each period of the slot layout. |
| `HomSumSlots` | Performs slot-axis reduction over consecutive `internal_n // nb_cols` elements, simultaneously across all `nb_cols` groups (columns)..                         |

## What `k` means

### Plaintext execution

`forward_clear` computes on the input's slot layout, as the ciphertext holds it,
and returns what decryption reads back:

- The slot axis of a value is laid out in rings of `internal_n` slots. A slot
  axis of at most `n_slots` values (its period) is zero-padded to `n_slots`, and
  the period is repeated over the ring. A longer slot axis spans whole rings,
  the last one zero-padded.
- The operator acts on those slots, padding and repeats included, so padding
  can mix into the result (a rotation brings in zeros after the last value, a
  sum adds the padded slots).
- Decryption reads back the slots that hold the values, dropping the padding
  and the repeats, at the input's positions on the slot axis.

Clear execution of a pipeline (`HomomorphicPipeline.forward_clear`, which
traces it with `hom_params`) gives each slot operator its input's traced value
(slot axis `n_axis`, `n_slots`) and the ring size `internal_n`. A slot operator
run outside a traced pipeline (called on its own on tensors) raises
`RuntimeError`: without a trace, its slot axis and ring size are unknown.

The slot operators `HomSumSlots`, `HomExpand`, `HomPeriodicExtend`, `HomRunningSum`,
take a zero-padded slot axis. `HomRotateSum` and `HomRotateSumElementwise` are the
exceptions: they don't allow padding, their slot axis holds `n_slots` values,
or whole rings when `n_slots` is `internal_n`.

Per operator:

- `HomExpand` puts value `i` of the slot axis in every slot of the ring of
  output `i`: the values go on a new axis inserted at `expand_axis` (in the
  input's axes; -1 inserts before the last one), and the slot axis has
  `internal_n` slots. The slot axis holds `L <= n_slots` values, or tracing
  raises `ValueError`: the stages expand the whole period of `n_slots` slots,
  and output `i` reads slot `i` only, so the outputs of the padding are dropped
  and the values axis has `L` entries. An `expand_axis` outside
  `[-(rank + 1), rank]` raises `ValueError`.
- `HomPeriodicExtend` gives value `j` of a slot axis of `length` values the value
  `j mod n_slots` of the input's period, its zero padding included, and keeps
  the period. The input's slot axis holds `L <= n_slots` values and `length` is
  a positive multiple of `n_slots`, at most `internal_n`, or tracing raises
  `ValueError`. Left out, `length` is all the slots of the section's ring. The
  ciphertext already repeats the period over the ring, so the op costs nothing:
  no key switch, no level.
  In `client_pre` and `client_post` the input is a clear tensor with no slot
  axis and no padding: the client repeats axis `dim` to `length` values, a
  positive multiple of the axis's size. `dim` is required there, and not allowed in
  `hom`, which always repeats the slot axis. A `client_pre` repeat makes the
  input longer, so the pipeline's `n_slots` must be at least `length`. With a
  ring switch the client's ring is the small one: a longer repeat goes in `hom`,
  after the switch.
- `HomRunningSum` along `cumsum_axis`, when it is not the slot axis, is a
  cumulative sum. Along the slot axis, each period of `n_slots` slots is `k`
  rows of `n_slots / k` columns (`k` defaults to `n_slots`), and the sum runs
  down the rows of all blocks (row `r` of every block, then row `r + 1`); the
  blocks are the rings of the slot axis, or the entries of
  `blocks_axis_external`. `k` must be a power of 2 dividing `n_slots`. The ring
  repeats the period, so every repeat gets the same sums and the output keeps
  the input's shape and `n_slots`. The slot axis holds at most `n_slots`
  values, or whole rings when `n_slots` is `internal_n`, or tracing raises
  `ValueError`; its zero padding stays zero in the output.
- `HomSumSlots` adds, in each period of `n_slots` slots, the `n_slots / nb_cols`
  slots `nb_cols` apart: slot `j` gets `x[j] + x[j + nb_cols] + ...`, and the
  output's period is `nb_cols`. `nb_cols` (by default 1, the sum of the period)
  must be a power of 2 dividing `n_slots`. With `reduce_output` (the default)
  the output's slot axis holds the `nb_cols` sums; without it, it keeps the
  input's length and reads the sums repeated at `nb_cols`, which a slot axis
  over several rings needs. Without `reduce_output`, a slot axis of more than
  `nb_cols` values must hold a multiple of `nb_cols`, so its values end on a
  whole period.
- `HomRotateSum` rotates every ring and sums or stacks the requested views.
  Sum mode always includes the original input once; stack mode includes it
  only when `add_identity_rotation` is set.

### Homomorphic execution

`k` is the workload span in slots:

- In `HomExpand`, `k = n_slots` is how many slots the stages expand per input
  slot pattern (conceptually, you can think of this as creating `k`
  copies/positions); the outputs of the `L` values of the slot axis are kept.
- In `HomSumSlots`, `k = n_slots / nb_cols` is how many slot elements are reduced
  into a sum.
- In `HomRunningSum`, `k` is how many slot elements are aggregated in the
  running-sum range.

Because slot operations use rotations, the same op family can span a range of
execution styles: from highly parallel aggregation to staged trees. In staged
binary-style schedules, this is typically completed in `log2(k)` stages.

## Level/scale notes

- `HomExpand` and `HomRunningSum` consume levels because stages include masked
  multiplications in addition to rotations.
- `HomSumSlots` is rotation/addition-only in this model and does not consume
  levels.
- `HomConj` is a single key switch and does not consume levels.
- `HomCombineRealImag` is exact and free: no key switch, no level. `HomSplitRealImag` does not
  consume levels; its outputs are twice the parts, at the input's scale.
- `HomRotateSumElementwise` does not consume levels or change scale. Its
  rotations list has one entry per input element; an explicit identity may
  appear first, including the identity-only case. The slot axis must hold
  `n_slots` values, or whole rings when `n_slots` is `internal_n`.
- `HomExpand` and `HomRunningSum` compute consumed levels exactly from the
  selected stage count and `stages_per_level`.
- `stages_per_level` means "how many stages are packed into one consumed
  level". Consumed levels are `stage_count // stages_per_level`.
- Effective level drops are applied via modswitch tracing utilities.

### Stage model (exact)

- Stage count (tree depth) is selected in one of two ways:
  - Default schedule: exactly `log2(k)` stages.
  - User schedule: exactly `len(stage_sizes)` stages, with the contract
    `prod(stage_sizes) == k`.
- In user schedules, each entry in `stage_sizes` should be a power of 2
  (typically `>= 2`).
- `stages_per_level` controls level consumption after stage count is fixed.
  Consumed levels are `stage_count // stages_per_level`.
- `stages_per_level` is required to divide `stage_count` exactly.

Contract:

- Enforce `prod(stage_sizes) == k` and exact divisibility of `stage_count` by
  `stages_per_level` in your pipeline configuration.

### Numeric example

Given:
- `k = 64`
- `stage_sizes = [4, 2, 2, 4]`
- `stages_per_level = 2`

Then:
- `prod(stage_sizes) = 4 * 2 * 2 * 4 = 64 = k` (valid schedule)
- `stage_count = len(stage_sizes) = 4`
- `consumed_levels = 4 // 2 = 2`

If `stages_per_level = 3`, this setup is invalid because `3` does not divide
`stage_count=4`.

If `stages_per_level` is not set, the same setup consumes exactly `4` levels
(one level per stage).
