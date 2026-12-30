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
| `preset` | The ring size `n`, the secret key's Hamming weight and the size limit `max_log_qp`, chosen from `SecurityPreset` (see [Security presets](#security-presets)). `internal_n = n // 2` is the derived physical slot count, and controls packing capacity and cost envelope. |
| `n_slots` | Optional sub-ring slot count for the primary input (power of two). `None` means pack on the full ring (`internal_n`; with a ring switch, the small ring's). |
| `full_q_list_precision` | Level-budget blueprint (rows/cols structure). |
| `pt_scale` | Default plaintext scale for the primary encrypted input. |
| `decomposition_type` | Key-switch decomposition mode (`BV` or `HYBRID`). |
| `bv_gadget_bits` | Gadget base bits for `BV`. |
| `num_init_rows` | Bootstrap-oriented starting-budget cap for the primary input: initialize fewer active rows up front when the input is expected to be bootstrapped later. The rows are counted from the bottom of the chain: a fresh ciphertext holds the last `num_init_rows` rows of `full_q_list_precision`, plus the bootstrap base (and the StC rows with `slim_boot`), so the stages before the bootstrap consume the last rows. `0` keeps only the bootstrap base: nothing before the bootstrap can rescale (e.g. `HomMul(with_modswitch=False)`), and its output scale must be at most twice the bootstrap's message scale. `None` keeps all the pipeline rows. |
| `slim_boot` | Bootstrap StC first, at the bottom of the chain, then ModRaise, CtS and EvalMod. Default `False`. |
| `low_accuracy_boot` | Opt into the standalone, roughly 10-bit refresh for `n=32768`. Defaults to `False`. |
| `low_precision_boot` | Bootstrap with `LOW_PRECISION`'s profile rather than `FULL_PRECISION`'s: the profile sets the bootstrap's precision, the slot counts it serves and its chain. Default `False`. |
| `input_holds_stc_rows` | A fresh ciphertext also holds the bootstrap's StC rows, so the stages before the first bootstrap have those levels too. Default `False`. |
| `boot_stc_primes` | The number of primes in the bootstrap's StC section. Default `None` selects two for the standalone 39-bit refresh. Otherwise it uses one per DFT level, or, in a pipeline with `HomFusedBootstrap` ops, the primes that put a fused bootstrap's output on q0. A pipeline that uses levels between a fused bootstrap and the next one sets it. |

Fields populated during serialization:
- `boot_params`,
- `ring_switch_params`,
- `mod_chain`.

These are derived based on your graph (for example, when bootstrap or ring-switch ops appear).
Real or complex bootstrapping is selected per operation from its traced input slot type,
declared initially with `HomomorphicPipeline.input_is_complex`.

## Security presets

`preset` is one of the members of `SecurityPreset`. Each has 128-bit security with encryption errors of standard
deviation 3.2, which is fixed. The bounds are estimated under Heuristic 2 of Tabitha Ogilvie,
[On the Concrete Hardness Gap Between MLWE and LWE](https://eprint.iacr.org/2026/279), Cryptology ePrint Archive,
Paper 2026/279.

| Preset | Ring size `n` | Secret key | `max_log_qp` |
| --- | --- | --- | --- |
| `N11_UNIFORM_TERNARY` | 2^11 | uniform ternary | 53 |
| `N12_UNIFORM_TERNARY` | 2^12 | uniform ternary | 106 |
| `N13_UNIFORM_TERNARY` | 2^13 | uniform ternary | 214 |
| `N14_UNIFORM_TERNARY` | 2^14 | uniform ternary | 430 |
| `N15_UNIFORM_TERNARY` | 2^15 | uniform ternary | 868 |
| `N15_HW1024` | 2^15 | Hamming weight 1024 | 851 |
| `N15_HW192` | 2^15 | Hamming weight 192 | 736 |
| `N16_UNIFORM_TERNARY` | 2^16 | uniform ternary | 1749 |
| `N16_HW1024` | 2^16 | Hamming weight 1024 | 1707 |
| `N16_HW192` | 2^16 | Hamming weight 192 | 1475 |

`max_log_qp` is the most bits of QP a key or a ciphertext may have: the primes of a level together with the special
primes of its switch key. A prime counts as its bit size rounded to the nearest integer. The build raises
`ValueError` when the chain does not fit (see [Decomposition configuration](#decomposition-configuration)).

`HomParams.n`, `sk_hw`, `max_log_qp` and `err_std` read these values. With a ring switch, the small ring has its
own preset, which `HomRingSwitch` takes as `subring_preset` (`N11_UNIFORM_TERNARY` by default).

`InsecureRing(log_n=..., sk_hw=..., max_log_qp=...)` takes a preset's place on a ring outside this table. It has no
security guarantee and is meant for tests on toy rings only.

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
  - uses `bv_gadget_bits`,
  - the chain has no special primes.
  - The build raises `ValueError` when the whole chain exceeds the preset's `max_log_qp`.

- `HYBRID`:
  - A switch key holds the primes of the level it serves and its own special primes, and no key has more than the
    preset's `max_log_qp` bits in all.
  - The chain ends with special primes of 61 bits. Their number follows from the chain and `max_log_qp`: it holds
    as many as a key switch with a single digit can use within `max_log_qp`, at most one per 61 bits of the chain
    plus one.
  - The build raises `ValueError` when the chain and the minimum number of special primes exceed `max_log_qp`.
    A single 62-bit prime needs two special primes. A packed row such as `(62, 31)` holds two 31-bit primes,
    so one special prime suffices for that row.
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
ring's slots (1024 for the default `subring_preset`, `N11_UNIFORM_TERNARY`), and a larger `n_slots`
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
bootstraps: each `Bootstrap` and `HomFusedBootstrap` op's input and a ring-switched input, traced through the graph. A
bootstrap after an op that changes `n_slots` (e.g. `HomSumSlots`, `HomMuxConv`) gets its slot count's split from the
`per_n_slots` of its precision profile (`FULL_PRECISION` or `LOW_PRECISION`), and an input that is never bootstrapped
adds no levels.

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


## Standalone low-accuracy bootstrap

Use the ordinary `Bootstrap()` anywhere in the homomorphic pipeline. Set
`low_accuracy_boot=True` on `HomParams` for the whole chain. This example
starts on the base prime and restores six 30-bit levels per refresh.

```python
from lattica_build.base_classes.hom_pipeline import HomomorphicPipeline
from lattica_build.operators.fhe.h_bootstrap import Bootstrap
from lattica_build.params.params import HomParams, SecurityPreset

params = HomParams(
    preset=SecurityPreset.N15_HW1024, n_slots=16384,
    pt_scale=2**30, num_init_rows=0, low_accuracy_boot=True,
    full_q_list_precision=((60, 30),) * 3,
)
pipeline = HomomorphicPipeline(hom=Bootstrap(), input_shape=(16384,))
graph, tensors = pipeline.serialize(params)
```

To run operations before the first refresh, choose `num_init_rows` to
include their rows. Each row in this example holds two 30-bit primes.
For five levels, set `full_q_list_precision=((60, 30), (60, 30), (30,))`.
Both grids at scale `2**30` select the 39-bit EvalMod profile with two StC
primes. A five-level pipeline can request the previous 47-bit profile
with `boot_stc_primes=3`. Rebuild saved pipelines, keys and transcripts
when moving from the experimental two-prime schedule.

For the 30-bit grids, the first CtS factor consumes no prime. The two remaining factors share
62 bits. EvalMod uses 302 nominal bits at six levels and StC uses 52.
With a 57-bit base, 180 pipeline bits and three 61-bit special primes,
the maximum full-chain key has `log2(QP) ≈ 834.00`.

### Fast six-level profile and input scale

**Maximum input scale without a rescale at Bootstrap is `2**32`, inclusive.**
Select `full_q_list_precision=((52, 26),) * 3` with `low_accuracy_boot=True`.
You can keep `pt_scale=2**30` in the example above. The grid selects six
approximately 26-bit rescale primes, independent of the message scale.
The limit applies to the ciphertext reaching each `Bootstrap`, including
scale changes from earlier operations.

Prefer `2**30` when the pipeline allows it. At `2**32`, eight RTX 5090
tests with uniform input components in [−0.73, 0.73] measured 9.62–10.18
worst-slot bits. Constant inputs can lose more precision. At 16K complex
slots with every value equal to 1+i, the measured worst-slot precision
was 8.70 bits at `2**32` and 9.93 bits at `2**30`. The scale limit does
not guarantee a minimum number of accurate bits.

| Incoming ciphertext | Behavior |
|---|---|
| Scale at most `2**32` | Refresh directly, even if only the base prime remains. |
| Scale above `2**32` with a spare prime | Use that prime for one input rescale toward `2**26`. The extra work occurs before the refresh and all six levels are returned. |
| Scale above `2**32` on the base alone | Reject the input. Leave a prime available or arrange a lower scale in the preceding computation. |

`Bootstrap()` preserves the incoming scale by default, including after
internal normalization. `Bootstrap(target_output_scale=2**30)` instead
sets the output scale in the final transform. This requires no extra
rescale or application prime. It does not change the input limit.
For example, two inputs at `2**30` multiplied and rescaled by one 26-bit
prime can land near `2**34`. Account for this when planning the next refresh.
One spare prime cannot accommodate arbitrarily large scales.

The fast profile uses a 53-bit base, a 43-bit EvalMod exit and two 23-bit
StC factors. Three 61-bit special primes and a fourth 35-bit prime give a
full-chain `log2(QP) ≈ 834.58`. Rebuild models and keys when changing grids.

### Accuracy and deployment

The six-level schedule packs EvalMod into five rows. Rebuild saved
pipelines, evaluation keys and replay artifacts after this change.

Use 4,096, 8,192 or 16,384 slots at the refresh. Real and complex inputs
are supported. Typical worst-slot absolute error is around `2**-10` for
inputs with each component in `[-1, 1]` at scale `2**30`. Larger inputs,
other scales, accumulated input noise and repeated refreshes can increase
the error. The sine approximation is particularly sensitive to a nonzero
mean. Keep the default profile for higher precision.

On integration, the cuPQC profile automatically uses precomputed
tables. Its LCR key request uses the new optional divisor exponent field.
Update Studio, Toolkit and the native client together, then regenerate
keys and replay artifacts. Each ciphertext holds at most 16,384 slots.
To refresh 32,768 values, use an input shape of `(2, 16384)`.

Keep `low_precision_boot` and `slim_boot` disabled. The standalone
profile uses hybrid keys and CtS first. The builder checks the
actual prime product against the preset’s 851-bit limit, including the two special
primes at full Q. The backend also checks each key with its selected special
primes. The chain contains a pool of additional primes for use at lower
levels. Build the client and backend with matching profile support
and regenerate keys when changing profiles.
