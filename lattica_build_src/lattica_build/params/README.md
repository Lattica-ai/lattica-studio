# Params

`lattica-build` uses `HomParams` to define how your pipeline is represented in encrypted space.

Use this page to answer practical questions:
- how much level budget do I have,
- where can budget be spent,
- how do I keep scales compatible,
- which parameter knobs matter for my workload.

## What this package controls

The `params` package provides:
- the `HomParams` schema,
- level/scale tracing helpers,
- shape tracing helpers,
- prime selection for your configured modulus structure.

In practice, `HomParams` is the build-time contract between your graph and backend execution.

## `HomParams` at a glance

Main fields you will tune:

| Field | Why it matters |
| --- | --- |
| `n` | Ring size; `internal_n = n // 2` is the derived physical slot count, and controls packing capacity and cost envelope. |
| `n_slots` | Optional sub-ring slot count for the primary input (power of two). `None` means pack on the full ring (`internal_n`; with a ring switch, the small ring's). |
| `full_q_list_precision` | Level-budget blueprint. The low-accuracy profile supplies three rows by default. |
| `pt_scale` | Default plaintext scale for the primary encrypted input. |
| `decomposition_type` | Key-switch decomposition mode (`BV` or `HYBRID`). |
| `num_special_primes` | Required for standard `HYBRID`. Selected automatically for the low-accuracy profile. Use `0` for `BV`. |
| `bv_gadget_bits` | Gadget base bits for `BV`. |
| `err_std` | Encryption noise standard deviation. |
| `sk_hw` | Secret-key hamming weight (also used when bootstrapping params are created). |
| `num_init_rows` | Bootstrap-oriented starting-budget cap for the primary input: initialize fewer active rows up front when the input is expected to be bootstrapped later. The rows are counted from the bottom of the chain: a fresh ciphertext holds the last `num_init_rows` rows of `full_q_list_precision`, plus the bootstrap base (and the StC rows with `slim_boot`), so the stages before the bootstrap consume the last rows. `0` keeps only the bootstrap base: nothing before the bootstrap can rescale (e.g. `HomMul(with_modswitch=False)`), and its output scale must be at most twice the bootstrap's message scale. `None` keeps all the pipeline rows. |
| `slim_boot` | Bootstrap StC first, at the bottom of the chain, then ModRaise, CtS and EvalMod. Default `False`. |
| `low_accuracy_boot` | Opt into the standalone, roughly 10-bit refresh for `n=32768`. Defaults to `False`. |

Fields populated during serialization:
- `boot_params`,
- `ring_switch_params`,
- `mod_chain`.

These are derived based on your graph (for example, when bootstrap or ring-switch ops appear).
Real or complex bootstrapping is selected per operation from its traced input slot type,
declared initially with `HomomorphicPipeline.input_is_complex`.

## Level budget: rows/cols model

Unlike a single scalar "levels left" model, this library tracks level budget as an active subset of rows and columns.

This means levels are not treated as identical slots in a flat stack. Different rows can
carry different precision profiles, so you can spend budget with finer control over both
depth and precision at each stage of the graph.

Each `HomValue` carries:
- `active_rows`,
- `active_cols`,
- `pt_scale`.

`full_q_list_precision` defines the initial budget layout. Ops consume budget by dropping rows/cols.

If you want a simplified, near-uniform model, use repeated rows such as:

```python
full_q_list_precision = ((60, 30),) * N
```

for your chosen stage count `N`.

### Why this matters

Rows/cols let you plan budget spending with finer control:
- major steps via rows,
- finer granularity via cols inside a row.

This is especially useful when different parts of the graph have different level pressure.

### Designing custom `full_q_list_precision`

`full_q_list_precision` is a tuple of rows, and each row is a tuple of precision bit-sizes.

Example:

```python
full_q_list_precision = (
    (61, 35),
    (59, 33),
    (57, 31),
    (55,),
)
```

Design guidance:
- keep values in each row strictly decreasing,
- keep choices within available prime buckets,
- use multi-column rows when you want finer drop control,

Prime buckets are loaded from `good_primes_above.json`, and for a 62-bit row from `good_primes_below.json`, so
unsupported precision values will fail at build time. A row holds at most 62 bits.

## Modswitch controls in operators

Many ops expose:
- `with_modswitch`,
- `rows_budget`,
- and sometimes an op-level scale-up knob (often named `pt_scale`),
- and, on the ops that scale up a constant, `target_output_scale`.

How to think about them:

- `with_modswitch=True`: op may spend budget (drop row/col) in its optional modswitch step.
- `with_modswitch=False`: skip that drop in the optional step.
- `rows_budget`: restrict where drops are allowed (placement control, not amount control).

This lets you keep budget spending predictable in larger graphs.

## Scale control and compatibility

Level and scale are related but separate concerns:
- level asks whether ciphertext budget is still available,
- scale asks whether numeric magnitudes are aligned for stable arithmetic.

### Add/Sub vs Mul expectations

For binary arithmetic, keep this mental model:

- `add` / `sub`:
  - if inputs are at the same active rows/cols level, scales should match,
  - if levels differ, alignment to a common lower level (including scale alignment) is handled automatically.

- `mul`:
  - inputs are aligned to a common lower level,
  - scales are not matched before multiplication; output scale is the product of input scales,
  - when `with_modswitch=True`, the multiplication path may then scale back down by a prime during the optional drop step.

### Ops that scale up constants

Some ops multiply by constants, and scaling behavior depends on how constants are represented.

Packed constants are always scaled.
For non-packed constants, scale-up is applied when constants are non-integer.

An op-level `pt_scale` (`mul_scale` on `HomLinear`) sets the constant's scale-up, on `HomConstMul`, `HomMatMul` and
`HomLinear` with `with_modswitch=False` only: the output's scale is then the input's times `pt_scale`. With a mod
switch the output would land at that product divided by the dropped prime, which the build picks, so the op takes
`target_output_scale` instead. Avoid values that are too small, or precision can degrade.

### `target_output_scale`

Every op that scales up a constant also takes `target_output_scale`: the `pt_scale` its output should have.
The op then picks the constant's scale-up itself, `target_output_scale` × dropped primes ÷ input `pt_scale`,
and consumes the same levels as without it.

`Bootstrap` and `HomRingSwitch` take it too: their output is refreshed at that scale.

The build raises `ValueError` when:
- an op gets `target_output_scale` with `with_modswitch=False`: without a mod switch a target only sets the
  constant's scale, which `pt_scale` does,
- the op multiplies by no constant: a polynomial of degree 0, a `HomRunningSum` along another axis than the slot
  axis, a `HomExpand` or `HomRunningSum` with no stage.

It warns when the target puts each of the op's constants more than 10 bits (`MAX_TARGET_PRECISION_LOSS_BITS`) below
its scale without a target: the constant's rounding error grows by the same factor. A constant takes the n-th root of
the target's factor when n constants share it: the `stages_per_level` × levels masks of `HomExpand` and
`HomRunningSum`, the two plaintexts of a `HomMatMul` whose implementation kind is `'masks'`, and one constant
elsewhere (a polynomial's coefficients take all of it).

A target below the input's `pt_scale` also lowers the output's precision, whatever the constant's scale: the same
noise weighs more at a smaller scale.

### `with_modswitch=True` and net scale preservation

When `with_modswitch=True` and an op does not provide an explicit scale-up value,
the default behavior is that the same factor is used for scale-up and subsequent drop.

Practical consequence: that optional step can preserve net `pt_scale` while still spending one budget unit.

## Decomposition configuration

`decomposition_type` chooses key-switch decomposition mode:

- `BV`:
  - `num_special_primes` must be `0`,
  - uses `bv_gadget_bits`.

- `HYBRID`:
  - requires `num_special_primes > 0`,
  - derives `g_base_bits` from special-prime count: the toolkit splits the ciphertext primes of the whole chain
    into digits of at most `g_base_bits` bits, filled along the order the pipeline consumes them, and each key
    switch uses only the special primes its own largest digit needs.
  - With a bootstrap the chain is in the order its rescales consume the primes (`BootstrappingParams.chain_sections`):
    CtS, EvalMod, StC, the pipeline's, then q0 (SLIM: the pipeline's before StC's).

Pick decomposition settings with your backend performance profile in mind.

## Slot packing: `internal_n` vs `n_slots`

Two distinct quantities describe slot capacity:

- `internal_n` (read-only property, `n // 2`): the number of physical slots in a
  ciphertext. It is fixed by the ring size.
- `n_slots` (optional field, default `None`): the sub-ring the input is
  packed into. Must be a power of two. When it is smaller than `internal_n`, the
  data is repeated `internal_n // n_slots` times across the full ring physical slots.

Leave `n_slots` unset to pack on the full ring. When the pipeline starts with a
`HomRingSwitch`, the input is encrypted in the small ring, so unset means that
ring's slots (1024 for the default `log_n_subring=11`), and a larger `n_slots`
raises `ValueError`.

`HomParams.n_slots` is the sub-ring of the primary encrypted input. Additional
encrypted inputs get theirs from `HomomorphicPipeline.custom_n_slots`
(see [`base_classes/README.md`](../base_classes/README.md)); any input left
unspecified, primary or not, is packed on the full ring.

## Bootstrapping and ring-switch interaction

You do not usually set `boot_params`/`ring_switch_params` directly.
During pipeline serialization:
- presence of bootstrap or ring-switch ops can trigger internal derived params,
- the active mod chain is built from your `HomParams` plus those derived sections.

The bootstrap chain (its CtS and StC levels and CtS prime size) serves exactly the slot counts the pipeline
bootstraps: each `Bootstrap` op's input and a ring-switched input, traced through the graph. A bootstrap after an op
that changes `n_slots` (e.g. `HomSumSlots`, `HomMuxConv`) gets its slot count's split from `BOOT_PARAMS_PER_N_SLOTS`,
and an input that is never bootstrapped adds no levels.

For users, the key point is to size initial budget and scale assumptions to the graph you actually build.

## Slot-stage level behavior

For staged slot ops (`HomRunningSum`, `HomExpand`, `HomSumSlots`):
- `k` is the work size (for example: `HomExpand` expands the `k = n_slots` slots of one
  ciphertext's period, keeping one output per value of its slot axis, padding excluded,
  while `HomRunningSum` and `HomSumSlots` reduce/sum `k` elements),
- the schedule is implemented as a binary-tree-style staged structure,
- stage depth is `log2(k)` by default or `len(stage_sizes)` for custom schedule,
- custom schedule should satisfy `prod(stage_sizes) == k`,
- `HomRunningSum` and `HomExpand` consume levels because each stage multiplies by a mask,
- for those two ops, `stages_per_level` sets how many stages are packed into one consumed level,
- for those two ops, `stages_per_level` should divide the selected stage count.

`HomSumSlots` follows the staged structure but does not consume levels.

See the [slot-operator guide](../operators/slots/README.md) for a worked
example.

## Practical workflow

1. Start with a conservative `full_q_list_precision` and baseline `pt_scale`.
2. Build and serialize your graph.
3. If level budget fails, adjust row/col layout and `rows_budget` placement.
4. If scale compatibility fails (especially add/sub joins), adjust op-level scale controls.
5. Re-run until both level and scale traces are stable for your target graph.


## Choosing a bootstrap profile

Use the same `Bootstrap()` operator throughout a pipeline. The
`HomParams.low_accuracy_boot` flag selects one profile for the entire
pipeline, including a refresh inside `HomRingSwitch`. Studio checks the
destination ring when building or loading a pipeline with a refresh.

| `low_accuracy_boot` | Required `n` | Approximate precision | Application levels after refresh |
| --- | --- | --- | --- |
| `False` (default) | `2**16` | 16 bits | Set by `full_q_list_precision` |
| `True` | `2**15` | 10 bits | Set by `full_q_list_precision`, default six |

```python
from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.operators.fhe.h_bootstrap import Bootstrap
from lattica_build.params.params import HomParams

pipeline = HomomorphicPipeline(hom=Bootstrap(), input_shape=(16384,))
params = HomParams(n=2**15, pt_scale=2**30, low_accuracy_boot=True)
pipeline.serialize(params)
```

The low-accuracy profile supports 4096, 8192 and 16384 slots at each
refresh. It selects real or complex processing from the traced input.
It requires the default CtS-first mode, HYBRID decomposition and
`err_std=3.19`. It defaults to `sk_hw=1024`.

Both profiles restore all the application rows in `full_q_list_precision`
after every refresh. The low-accuracy profile defaults to
`((52, 26),) * 3` for six levels. For eight levels with 30-bit rescale
primes, use the following configuration.

```python
params = HomParams(
    n=2**15, pt_scale=2**30, low_accuracy_boot=True,
    full_q_list_precision=((60, 30),) * 4,
)
```

The low-accuracy builder keeps the application rows as specified. It
selects the longest prefix of the special-prime widths (61, 61, 61, 35)
that fits the 836-bit QP limit, with at least two special primes. An
explicit `num_special_primes` fixes the count. Studio rejects an oversized
chain. Larger lists can increase key size and latency.

**The largest incoming scale supported without rescaling is `2**32`,
inclusive.** Prefer `2**30` for more precision. Above the limit, keep one
spare rescale prime available on entry so the backend can normalize the
scale to approximately `2**26`. With only the base prime left, Studio
rejects that input. The normalization must fit in one rescale.

Each refresh preserves the incoming scale by default. You can set
`Bootstrap(target_output_scale=2**34)` without spending another level.
The next refresh checks its own incoming scale. Precision is approximate
and can drop on repeated refreshes or inputs with a large nonzero mean.
Regenerate keys and saved artifacts when changing profiles.
