# ML Operators

This folder contains model-oriented operators used to build encrypted inference graphs.

## What is here

| Operator | Description |
| --- | --- |
| `HomConv` | base convolution op (`OP_TYPE = HomOpType.Conv`) |
| `HomMatMul` | base matmul-like op (`OP_TYPE = HomOpType.MatMul`) |
| `HomAvgPool` | average pooling implemented as fixed depthwise convolution |
| `HomLinear` | composite op (`HomMatMul` + optional bias add) |
| `HomBatchNorm` | composite op (`const_mul` + `const_add`) |
| `HomConvBnFused` | pre-fuses Conv+BatchNorm tensors, then runs one conv op |
| `HomMuxConv` | convolution on the multiplexed packing (`OP_TYPE = HomOpType.MuxConv`) |
| `HomNjConv` | convolution between two maps in `NjLayout`, in the slot domain (`OP_TYPE = HomOpType.NjConv`) |

## Base vs composite in this folder

- Base ops map directly to backend op types (`HomConv`, `HomMuxConv`, `HomNjConv`, `HomMatMul`).
- Composite ops are graphs built from base ops (`HomLinear`, `HomBatchNorm`).
- `HomAvgPool` and `HomConvBnFused` both execute as a single `HomConv` backend op after parameter setup.

## Shape and scale notes

- `HomMatMul` broadcasts input shape against configured `dims`, then removes `mul_axis`.
- `HomMatMul` may update `n_axis` when `mul_axis` intersects the packed axis.
- `HomLinear` bias shape is derived from `dims` by removing `mul_axis`.
- `HomBatchNorm` stores its per-channel constants in the shape `dims`: `(C, 1)` for an input of shape `[C, H * W]`.
- `HomConv` and `HomMuxConv` accept real or complex inputs. Weights and bias must be real.
- `HomMuxConv` takes the slots on the last axis, packed by its `MuxLayout`. Axes before them are a batch of maps,
  one ciphertext each, all convolved with the same weights; the output is `(*batch, output slots)`.
- `keep_gap=True` (square stride, `C_out = stride * C_in`): a strided `HomMuxConv` keeps the gap its stride opens
  instead of compacting the output. Far fewer rotations, but the map keeps the input's period, which slows the
  `n_slots`-dependent ops after it.
- `HomMuxConv` and `HomNjConv` share `HomSlotConv`: the same arguments (`kernel_shape`, `image_hw`, `stride`,
  `padding`, `dilation`, `bias`, `groups`), each on its own layout. `groups` is torch's: `kernel_shape` is
  `(C_out, C_in / groups, kh, kw)`.
- `HomNjConv` takes a ciphertext whose first values are the input map's in `NjLayout` (natural order) and returns the
  output map's values in ciphertexts of the same slot count: `(n_slots,)` when one holds the map, `(parts, n_slots)`
  only when none does. `NjLayout` keeps a `(C, 8p, 8p)` map as slices, the layout `HomFusedBootstrap` and
  `HomFusedSlotsToCoefs` work on: padded, `C p**2` slices of 128 values, one 8 x 8 sub-image and zeros each, or dense,
  `C p**2 / 2` slices of 128 values, one 16 x 8 sub-image each, at an even p, and `C p**2` slices of 64 values, one
  8 x 8 sub-image each, at an odd p. A padded layout's `pad` is the number of zeros after each row of a sub-image (at
  most 3), which the fused convolutions read as their zero padding: a conv tail of kernel size `k` on a padded map at
  `p` phases needs `pad >= ceil((k // 2) / p)`. One network uses one `pad` for all its padded maps. The two fused ops
  take the map's `phases`; with a stride the output map is in `NjLayout(., p / stride)`. A map has the channels that
  its values hold, and a layer may use fewer of them: it reads and writes the map's first channels, and the others
  stay zero.

## Parameterization notes

- `HomConvBnFused` computes fused tensors from Conv+BN stats before execution.
- `HomAvgPool` uses a fixed normalized kernel (`1 / (kh * kw)`).

