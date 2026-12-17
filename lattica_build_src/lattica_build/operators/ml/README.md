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
| `HomCtMatMul` | composite op: product of two encrypted square matrices |
| `HomConvBnFused` | pre-fuses Conv+BatchNorm tensors, then runs one conv op |
| `HomMuxConv` | convolution on the multiplexed packing (`OP_TYPE = HomOpType.MuxConv`) |
| `HomMuxConvBnFused` | `HomMuxConv` with a BatchNorm folded into its weight and bias in `set_data` |

## Base vs composite in this folder

- Base ops map directly to backend op types (`HomConv`, `HomMuxConv`, `HomMatMul`).
- Composite ops are graphs built from base ops (`HomLinear`, `HomBatchNorm`, `HomCtMatMul`).
- `HomAvgPool` and `HomConvBnFused` both execute as a single `HomConv` backend op after parameter setup.

## Shape and scale notes

- `HomMatMul` broadcasts input shape against configured `dims`, then removes `mul_axis`.
- `HomMatMul` may update `n_axis` when `mul_axis` intersects the packed axis.
- `HomMatMul` with `rotations` takes a square matrix on the slot axis by its diagonals, one row of the data per
  rotation, and keeps the input's shape. A permutation of the slots costs only its nonzero diagonals this way.
- `HomCtMatMul(d)` multiplies two real d x d matrices, each one `HomValue` of shape `(d * d,)` holding the matrix
  row by row in a slot period of `d * d`. The product has the same layout and takes three levels.
- `HomLinear` bias shape is derived from `dims` by removing `mul_axis`.
- `HomBatchNorm` stores affine constants as `(-1, 1, 1)` for channel-first broadcasting.
- `HomConv` and `HomMuxConv` accept real or complex inputs. Weights and bias must be real.
- `HomMuxConv` takes the slots on the last axis, packed by its `MuxLayout`. Axes before them are a batch of maps,
  one ciphertext each, all convolved with the same weights; the output is `(*batch, output slots)`.
- `keep_gap=True` (square stride, `C_out = stride * C_in`): a strided `HomMuxConv` keeps the gap its stride opens
  instead of compacting the output. Far fewer rotations, but the map keeps the input's period, which slows the
  `n_slots`-dependent ops after it.

## Parameterization notes

- `HomConvBnFused` computes fused tensors from Conv+BN stats before execution.
- `HomAvgPool` uses a fixed normalized kernel (`1 / (kh * kw)`).

