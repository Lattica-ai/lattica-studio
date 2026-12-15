"""See `params/README.md` for usage details."""

import math
from typing import Sequence, Tuple

import torch

from lattica_build.base_classes.hom_value import HomValue, TensorShape


def to_pos_axis(axis: int, shape: TensorShape) -> int:
    if axis >= 0:
        return axis
    else:
        return axis + len(shape)

def resolve_n_axis(tensor_shape: TensorShape, n_axis: int | None, internal_n: int | None, n_slots: int | None) -> int | None:
    rank = len(tensor_shape)

    if n_axis is not None:
        return to_pos_axis(n_axis, tensor_shape)

    if internal_n is None:  # No internal_n provided, cannot infer n-axis
        return None

    pads = [
        (internal_n - dim) % internal_n
        for dim in tensor_shape
    ]

    resolved_n_axis = int(min(range(rank), key=lambda i: pads[i]))
    if n_slots is not None:
        if n_slots != internal_n and tensor_shape[resolved_n_axis] > n_slots:
            raise ValueError(
                f"Cannot resolve n_axis: tensor_shape={tensor_shape}, internal_n={internal_n}, n_slots={n_slots}."
                f"Resolved axis {resolved_n_axis} has size {tensor_shape[resolved_n_axis]} which exceeds n_slots={n_slots}."
            )
    return resolved_n_axis

def to_neg_axis(axis: int, shape: TensorShape) -> int:
    if axis < 0:
        return axis
    rank = len(tuple(shape))
    return axis - rank

def infer_combined_n_slots(n_slots_1: int | None, n_slots_2: int | None) -> int | None:
    """Compute the n_slots of the result of combining two ciphertexts of n_slots_1 and n_slots_2 slots:
    - if one of them is None, return the other;
    - if they are equal, return that value;
    - if one of them is 1, return the other;
    - otherwise, raise ValueError (this pair is not supported).
    """
    if n_slots_1 is None or n_slots_2 is None:
        return n_slots_2 if n_slots_1 is None else n_slots_1
    if n_slots_1 != n_slots_2 and 1 not in (n_slots_1, n_slots_2):
        raise ValueError(f"Cannot combine ciphertexts of periods (n_slots) {min(n_slots_1, n_slots_2)}, "
                         f"{max(n_slots_1, n_slots_2)}: the periods must be equal, or one of them 1")
    return max(n_slots_1, n_slots_2)


def has_zero_padding(value: HomValue, internal_n: int | None) -> bool:
    """Whether the slot axis of `value` is zero-padded: its last ring holds fewer values than the period."""
    if value.n_axis is None or value.n_slots is None:
        return False
    length = value.tensor_shape[value.n_axis]
    if internal_n is not None:
        length = length % internal_n or internal_n
    return length < value.n_slots


def fills_zero_padding(input: HomValue, output: HomValue, internal_n: int | None) -> bool:
    """Check whether adding `input` fills the zero padding of `output`: `input` has a smaller n_slots than `output`,
    so its repeats land in the slots that `output` keeps at zero."""
    return has_zero_padding(output, internal_n) and input.n_slots is not None and input.n_slots < output.n_slots


def broadcasts_period_over_ring(input: HomValue, dims: TensorShape | None, internal_n: int | None) -> bool:
    """Whether `input`, one period on its slot axis (n_slots values, n_slots < internal_n), meets a constant of shape
    `dims` that spans the ring on that axis (internal_n values). The ciphertext repeats its period over the ring, so
    the slot axis broadcasts as its internal_n slots."""
    if dims is None or internal_n is None or input.n_axis is None or input.n_slots is None:
        return False
    slot_axis = to_neg_axis(input.n_axis, input.tensor_shape)
    if len(dims) < -slot_axis:
        return False
    return input.tensor_shape[slot_axis] == input.n_slots < internal_n == dims[slot_axis]


def repeat_period_over_ring(x: torch.Tensor, input: HomValue | None, dims: TensorShape,
                            internal_n: int | None) -> torch.Tensor:
    """The clear value `x` of `input` as a constant of shape `dims` meets it: with its period repeated over the ring
    when `broadcasts_period_over_ring`, as the ciphertext holds it, and as it is otherwise."""
    if input is None or not broadcasts_period_over_ring(input, dims, internal_n):
        return x
    repeats = [1] * x.dim()
    repeats[to_pos_axis(input.n_axis, input.tensor_shape)] = internal_n // input.n_slots
    return x.repeat(*repeats)


def infer_broadcast_output_shape(*inputs: Sequence[HomValue], dims: TensorShape | None = None,
                                 internal_n: int | None = None) -> HomValue:
    """The broadcast shape of the inputs and a constant of shape `dims`. One period of a slot axis broadcasts over the
    ring against a constant spanning the ring (see broadcasts_period_over_ring); the caller sets the result's period."""
    shapes_to_broadcast = list(input.tensor_shape for input in inputs)
    if dims is not None:
        if len(inputs) == 1 and broadcasts_period_over_ring(inputs[0], dims, internal_n):
            shape = list(inputs[0].tensor_shape)
            shape[to_pos_axis(inputs[0].n_axis, inputs[0].tensor_shape)] = internal_n
            shapes_to_broadcast[0] = tuple(shape)
        shapes_to_broadcast.append(dims)
    output_shape = torch.broadcast_shapes(*shapes_to_broadcast)
    n_slots = inputs[0].n_slots
    for input in inputs[1:]:
        n_slots = infer_combined_n_slots(n_slots, input.n_slots)

    if inputs[0].n_axis is None:
        return inputs[0].make_copy(tensor_shape=output_shape, n_slots=n_slots)

    # n_axis_neg is identical for the input and output shapes.
    n_axis_neg = to_neg_axis(inputs[0].n_axis, inputs[0].tensor_shape)

    # if there is more than one HomValue, ensure they all have the same n_axis
    for input in inputs:
        input_n_axis_neg = to_neg_axis(input.n_axis, input.tensor_shape)
        if not input_n_axis_neg == n_axis_neg:
            raise ValueError(f"Cannot broadcast ciphertexts with different n_axis,"
                             f"but got {input_n_axis_neg} and {n_axis_neg}.")
        if not input.tensor_shape[input_n_axis_neg] == inputs[0].tensor_shape[n_axis_neg]:
            raise ValueError(f"Cannot broadcast ciphertexts with different n_axis sizes,"
                             f"but got {input.tensor_shape[input_n_axis_neg]} and "
                             f"{inputs[0].tensor_shape[n_axis_neg]}.")

    return inputs[0].make_copy(tensor_shape=output_shape, n_axis=n_axis_neg, n_slots=n_slots)

def infer_constant_packing_n_slots(input: HomValue, dims: TensorShape, internal_n: int | None) -> int | None:
    """The period of `input` combined with a constant of shape `dims` (ConstAdd, ConstMul, a MatMul on another
    axis than the slot axis): a constant spanning more slots than the input's period holds a different value per
    repeat, so it is packed over the whole ring and the result's period becomes internal_n."""
    if input.n_axis is None or input.n_slots is None or internal_n is None:
        return input.n_slots
    slot_axis = to_neg_axis(input.n_axis, input.tensor_shape)
    constant_slots = dims[slot_axis] if len(dims) >= -slot_axis else 1
    return internal_n if constant_slots > input.n_slots else input.n_slots

def insert_position(axis: int, rank: int) -> int:
    """The position, among the `rank` axes of a tensor, where an axis inserted at `axis` goes (it then sits before
    the axis that was at that position). A non-negative axis is its own position, up to `rank` (after the last
    axis). A negative axis counts from the end of the existing axes: -1 inserts before the last axis, -rank before
    the first, and -(rank + 1) before the last axis again. Any other axis raises ValueError."""
    if not -(rank + 1) <= axis <= rank:
        raise ValueError(f"Cannot insert an axis at {axis} in a tensor of rank {rank}: "
                         f"expected an axis in [{-(rank + 1)}, {rank}].")
    if axis >= 0:
        return axis
    if axis >= -rank:
        return axis + rank
    return max(rank - 1, 0)

def infer_insert_axis_output_shape(input: HomValue, axis: int, size: int) -> HomValue:
    output_shape = (*input.tensor_shape[:axis], size, *input.tensor_shape[axis:])

    if input.n_axis is None:
        return input.make_copy(tensor_shape=output_shape)

    return input.make_copy(
        tensor_shape=output_shape,
        n_axis=input.n_axis + (1 if axis <= input.n_axis else 0)
    )

def infer_remove_axis_output_shape(input: HomValue, axis: int) -> HomValue:
    axis = to_pos_axis(axis, input.tensor_shape)
    if axis == input.n_axis:
        raise ValueError(f"Cannot remove {axis=} because n_axis == axis.")

    output_shape = input.tensor_shape[:axis] + input.tensor_shape[axis + 1:]

    if input.n_axis is None:
        return input.make_copy(tensor_shape=output_shape)

    return input.make_copy(
        tensor_shape=output_shape,
        n_axis=input.n_axis - (1 if axis < input.n_axis else 0),
    )

def _is_full_slice(entry) -> bool:
    return (
        isinstance(entry, slice)
        and entry.start is None
        and entry.stop is None
        and (entry.step is None or entry.step == 1)
    )


def expand_ellipsis(key, ndim: int) -> tuple:
    if key is Ellipsis:
        return (slice(None),) * ndim
    if not isinstance(key, tuple):
        key = (key,)

    ellipsis_count = sum(1 for entry in key if entry is Ellipsis)
    if ellipsis_count > 1:
        raise ValueError("HomSlice indexer may contain at most one Ellipsis.")

    if ellipsis_count == 0:
        if len(key) > ndim:
            raise ValueError(
                f"HomSlice indexer specifies {len(key)} axes but tensor rank is {ndim}."
            )
        # NumPy/PyTorch: short indexers are padded with full slices on the right.
        expanded = key + (slice(None),) * (ndim - len(key))
    else:
        ellipsis_idx = key.index(Ellipsis)
        n_specified = len(key) - 1
        if n_specified > ndim:
            raise ValueError(
                f"HomSlice indexer specifies {n_specified} axes but tensor rank is {ndim}."
            )
        n_fill = ndim - n_specified
        expanded = key[:ellipsis_idx] + (slice(None),) * n_fill + key[ellipsis_idx + 1:]

    if len(expanded) != ndim:
        raise ValueError(
            f"HomSlice indexer length {len(expanded)} does not match tensor rank {ndim}."
        )
    return expanded


def resolve_single_axis_index(key, ndim: int) -> tuple[int, int | slice]:
    """Resolve a torch-style indexer to a single (dim, int|slice) HomSlice key."""
    expanded = expand_ellipsis(key, ndim)
    active = [(i, entry) for i, entry in enumerate(expanded) if not _is_full_slice(entry)]
    if len(active) == 0:
        raise ValueError("HomSlice requires exactly one active axis, but indexer is all full slices.")
    if len(active) > 1:
        dims = [i for i, _ in active]
        raise ValueError(
            f"HomSlice supports only a single active axis, but indexer touches axes {dims}."
        )
    dim, entry = active[0]
    if not isinstance(entry, (int, slice)):
        raise TypeError(
            f"HomSlice only supports int or slice indexing, got {type(entry).__name__}."
        )
    return dim, entry


def infer_reduce_axis_output_shape(input: HomValue, dim: int, keep_dim: bool) -> HomValue:
    res = infer_remove_axis_output_shape(input, dim)
    if keep_dim:
        res = infer_insert_axis_output_shape(res, dim, 1)
    return res
