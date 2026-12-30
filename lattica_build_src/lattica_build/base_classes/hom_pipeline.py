"""See `base_classes/README.md` for usage details."""

import copy
import inspect
import json
import os
import zipfile
from pathlib import Path
import base64

from lattica_build.base_classes.hom_op import HomOp
from lattica_build.base_classes.hom_value import HomValue, TensorShape
from torch import Tensor
import torch
from dataclasses import field
from typing import Optional, Dict, Tuple, Sequence, Union, BinaryIO

from lattica_build.params.level_and_scale_tracing import ModulusChain, init_active_rows_cols
from lattica_build.params.shape_tracing import resolve_n_axis
from lattica_build.serialization.hom_op_pb2 import HomOpType
from dataclasses import dataclass
import enum

from safetensors.torch import load as safetensors_load, save as safetensors_save

from lattica_build.operators.composite.module_list import ModuleListHomOp
from lattica_build.operators.composite.sequential import SequentialHomOp
from lattica_build.params.bootstrapping_params import BootstrappingParams, bootstrap_precision, supports_low_split
from lattica_build.params.params import HomParams, DecompositionType, resolve_n_slots


def load_tensors(tensors_bytes: bytes) -> Dict[str, Tensor]:
    """Load the pipeline tensors and restore complex tensors recorded as real pairs."""
    tensors = safetensors_load(tensors_bytes)
    header_len = int.from_bytes(tensors_bytes[:8], "little")
    metadata = json.loads(tensors_bytes[8:8 + header_len]).get("__metadata__") or {}
    for name in json.loads(metadata.get("complex_tensors", "[]")):
        tensors[name] = torch.view_as_complex(tensors[name].contiguous())
    return tensors


class PipeSec(enum.StrEnum):
    CLIENT_PRE  = enum.auto()
    HOM         = enum.auto()
    CLIENT_POST = enum.auto()

_GRAPH_FILENAME   = "hom_pipeline.json"
_TENSORS_FILENAME = "hom_pipeline.safetensors"

_DEFAULT_VERIFICATION_ACCURACY = 1 / 2 ** 10

@dataclass(kw_only=True)
class HomomorphicPipeline:
    client_pre:  Optional[Sequence[HomOp]] = None
    hom:         HomOp
    client_post: Optional[Sequence[HomOp]] = None

    client_preprocessing_data: bytes = b""  # Additional raw data to be sent to the query client
    input_is_complex: bool | dict[str, bool] = False
    input_shape: TensorShape | dict  = field(default_factory=tuple)

    # Optional per-input plaintext scales for additional encrypted inputs.
    # Keys must match names from input_shape when input_shape is a dict.
    custom_scales: Dict[str, int]    = field(default_factory=dict)
    # Optional per-input n_slots for additional encrypted inputs. The primary input
    # takes its n_slots from hom_params.n_slots; an input left out (or None) is on the full ring.
    # Keys must match names from input_shape when input_shape is a dict.
    custom_n_slots: Dict[str, Optional[int]] = field(default_factory=dict)
    n_axis: Optional[int]  = None

    # Set True to skip compile-time verification.
    skip_verification: bool = False
    verification_data: dict  = field(default_factory=dict)


    def __post_init__(self):
        if self.client_pre is not None:
            self.client_pre =SequentialHomOp(*self.client_pre)
        if self.client_post is not None:
            self.client_post =SequentialHomOp(*self.client_post)

        hom_input_names = list(inspect.signature(self.hom.forward).parameters)
        self.primary_input_name = hom_input_names[0]

        if isinstance(self.input_shape, dict):
            unknown_input_names = [name for name in self.input_shape if name not in hom_input_names]
            if unknown_input_names:
                raise ValueError(f"input_shape contains unknown inputs: {unknown_input_names}")

            missing_input_names = [name for name in hom_input_names if name not in self.input_shape]
            if missing_input_names:
                raise ValueError(f"input_shape is missing required inputs: {missing_input_names}")
        else:
            self.input_shape = {self.primary_input_name: self.input_shape}

        if isinstance(self.input_is_complex, bool):
            self.input_is_complex = dict.fromkeys(self.input_shape, self.input_is_complex)
        else:
            unknown = self.input_is_complex.keys() - self.input_shape.keys()
            if unknown:
                raise ValueError(f"input_is_complex contains unknown inputs: {sorted(unknown)}")
            self.input_is_complex = dict.fromkeys(self.input_shape, False) | self.input_is_complex

        if self.primary_input_name in self.custom_scales:
            raise ValueError("custom_scales cannot override the primary pipeline input")

        unknown_scale_names = [name for name in self.custom_scales if name not in self.input_shape]
        if unknown_scale_names:
            raise ValueError(f"custom_scales contains unknown inputs: {unknown_scale_names}")

        if self.primary_input_name in self.custom_n_slots:
            raise ValueError(
                "custom_n_slots cannot override the primary pipeline input; "
                "set HomParams.n_slots instead")

        unknown_n_slots_names = [name for name in self.custom_n_slots if name not in self.input_shape]
        if unknown_n_slots_names:
            raise ValueError(f"custom_n_slots contains unknown inputs: {unknown_n_slots_names}")

    def _get_pipe_section(self, section: PipeSec) -> Optional[HomOp]:
        match section:
            case PipeSec.CLIENT_PRE:
                if self.client_pre is None:
                    raise ValueError("client_pre section is None")
                return self.client_pre
            case PipeSec.HOM:
                if self.hom is None:
                    raise ValueError("hom section is None")
                return self.hom
            case PipeSec.CLIENT_POST:
                if self.client_post is None:
                    raise ValueError("client_post section is None")
                return self.client_post

    def set_data(self, name: str | int | tuple[int, ...] | None, *data: Tensor, section: PipeSec = PipeSec.HOM) -> None:
        self._get_pipe_section(section).set_data(*data, name=name)

    def forward_clear(self, *inputs, hom_params=None, artifact=None, **named_inputs):
        """Run the complete pipeline on clear torch tensors: its traced graph is run, so each op computes on its
        input's traced layout and the result matches the ciphertext's.

        artifact: a pipeline already built, so it isn't serialized again. Pass what `build()` returned, the
            path to its zip, or the bytes from `serialize()` or `load()`. Rebuild it if you change the pipeline's
            weights or params, otherwise the old version runs.
        hom_params: without an artifact, the params the pipeline is serialized with, on each call.
        """
        if artifact is None and hom_params is None:
            raise TypeError("forward_clear needs hom_params to serialize the pipeline, or an artifact")
        input_names = list(inspect.signature(self.hom.forward).parameters)
        if inputs and named_inputs:
            raise TypeError("forward_clear accepts positional or named inputs, not both")
        if named_inputs:
            unknown = set(named_inputs) - set(input_names)
            missing = set(input_names) - set(named_inputs)
            if unknown or missing:
                raise TypeError(
                    f"Invalid clear inputs; unknown={sorted(unknown)}, "
                    f"missing={sorted(missing)}"
                )
            values = [named_inputs[name] for name in input_names]
        else:
            values = list(inputs)
            if len(values) != len(input_names):
                raise TypeError(f"Expected {len(input_names)} clear inputs, got {len(values)}")
        if not all(torch.is_tensor(value) for value in values):
            raise TypeError("forward_clear inputs must be torch.Tensor instances")
        for name, value in zip(input_names[1:], values[1:]):
            if tuple(value.shape) != tuple(self.input_shape[name]):
                raise ValueError(f"Clear input '{name}' has shape {tuple(value.shape)}; "
                                 f"expected {tuple(self.input_shape[name])}.")

        from lattica_build.serialization.clear_execution import run_clear_graph

        if artifact is None:
            graph_bytes, tensors_bytes = self.serialize(hom_params)
        elif isinstance(artifact, tuple):
            graph_bytes, tensors_bytes = artifact
        else:
            # A BuildArtifact holds the path of the zip build() wrote
            graph_bytes, tensors_bytes = self.load(getattr(artifact, "path", artifact))
        pipeline_ir = json.loads(graph_bytes)
        graph = pipeline_ir['pipeline_sections']
        for index, name in enumerate(input_names):
            if values[index].is_complex() and not pipeline_ir['input_is_complex'][name]:
                raise ValueError(f"The pipeline expects real slots for input {name!r}.")
            if pipeline_ir['input_is_complex'][name]:
                values[index] = values[index].to(torch.complex128)
        tensors = load_tensors(tensors_bytes)

        def resolve_data(section, path):
            node = graph[section]
            for index in path:
                node = node['child_ops'][index]
            data = tuple(tensors[ref] for ref in node['data_ref'])
            return data[0] if len(data) == 1 else data

        return run_clear_graph(graph, values[0], dict(zip(input_names[1:], values[1:])), resolve_data)

    def add_client_preprocessing_data(self, binary_data: bytes) -> None:
        self.client_preprocessing_data = binary_data

    def _resolved_custom_n_slots(self, hom_params: HomParams) -> Dict[str, int]:
        """Resolve the n_slots of every additional encrypted input to an int: its value in custom_n_slots, or the full
        ring when it is left out or None. The trace and the serialized custom_n_slots both take it from here."""
        return {name: resolve_n_slots(self.custom_n_slots.get(name), hom_params.internal_n)
                for name in self.input_shape if name != self.primary_input_name}

    def _serialize_pipeline_sections(self, tensors, hom_params, shapes_only=False, on_leaf_op=None):
        """
        Serialize the pipeline into its execution sections.

        For each pipeline section X, the method X.serialize(...) receives as input
        one or more HomValue objects in accordance with its X.forward(...) signature.
        It returns the serialized section (a json string) along with the output HomVal
        of this section.

        :param tensors: Tensor registry used to collect tensors referenced by the pipeline.
        :param hom_params: Homomorphic encryption parameters used during serialization (e.g. internal_n).
        :param shapes_only: trace the client preprocessing and homomorphic sections for shapes only (no levels, scales
            or op data), so hom_params needs no modulus chain yet; returns after the homomorphic section.
        :param on_leaf_op: called on every leaf op of the homomorphic section (see _bootstrap_slot_counts).
        """

        enc_params = hom_params.ring_switch_params or hom_params
        active_rows, active_cols = (None, None) if shapes_only else init_active_rows_cols(hom_params)
        hom_input_names = list(inspect.signature(self.hom.forward).parameters)
        n_slots = {self.primary_input_name: hom_params.n_slots, **self._resolved_custom_n_slots(hom_params)}
        # Without n_axis: it is resolved below, on the shape the homomorphic section receives.
        hom_inputs = [
            HomValue(
                id=name,
                tensor_shape=self.input_shape[name],
                active_rows=copy.deepcopy(active_rows),
                active_cols=copy.deepcopy(active_cols),
                pt_scale=self.custom_scales.get(name, hom_params.pt_scale),
                custom_input_ref=None if name == self.primary_input_name else name,
                n_slots=n_slots[name],
                is_complex=self.input_is_complex[name],
            ) for name in hom_input_names
        ]

        ser_sections = {}

        if self.client_pre is not None:
            # Preprocessing is performed on the first (main) input only, and without n_axis.
            ser_sections[PipeSec.CLIENT_PRE], hom_inputs[0] = self.client_pre.serialize(
                tensors, hom_inputs[0], hom_params=enc_params, client_mode=True
            )

        # The slot axis of each input, from the shape the homomorphic section receives: client_pre's output for the
        # primary input, which is encrypted under enc_params.
        for name, hom_input in zip(hom_input_names, hom_inputs):
            hom_input.n_axis = resolve_n_axis(
                tensor_shape=hom_input.tensor_shape,
                n_axis=self.n_axis,
                internal_n=(enc_params if name == self.primary_input_name else hom_params).internal_n,
                n_slots=hom_input.n_slots,
            )

        # Save the tensor_shape produced by client_pre to determine the
        # shape of the input ciphertexts. This is sent to the query client
        # so that it can encrypt the input data correctly.
        ser_sections['input_shape_to_hom_section'] = hom_inputs[0].tensor_shape

        ser_sections[PipeSec.HOM], hom_out_val = self.hom.serialize(
            tensors, *hom_inputs, hom_params=hom_params, primary_input_name=self.primary_input_name,
            shapes_only=shapes_only, on_leaf_op=on_leaf_op,
        )
        if shapes_only:
            return ser_sections

        if self.client_post is not None:
            hom_out_val = copy.deepcopy(hom_out_val)
            hom_out_val.n_axis = None
            ser_sections[PipeSec.CLIENT_POST], _ = self.client_post.serialize(
                tensors, hom_out_val, hom_params=hom_params, client_mode=True
            )

        return ser_sections


    def _validate_verification_data_keys(self):
        """
        Verify the verification data keys are ones the compiler knows how to use.
        Fail on unknown keys instead of silently dropping them - which will cause an
        'accuracy verification failed' error.
        """
        unknown_keys = set(self.verification_data) - set(self.input_shape) - {'accuracy', 'expected_output'}
        if unknown_keys:
            raise ValueError(
                f"verification_data has unknown keys: {sorted(unknown_keys)}. "
                f"Valid keys: input names {list(self.input_shape)}, 'accuracy', 'expected_output'.")

    def _serialize_verification_data(self, tensors):
        """Export only user-supplied verification tensors, never compute a reference."""
        self._validate_verification_data_keys()

        accuracy = self.verification_data.get('accuracy', _DEFAULT_VERIFICATION_ACCURACY)
        if not isinstance(accuracy, (float, int)):
            raise ValueError("verification_data['accuracy'] must be a float or int")
        for input_name in self.input_shape:
            if input_name in self.verification_data:
                tensors[f'ver_input_{input_name}'] = self.verification_data[input_name]
        if 'expected_output' in self.verification_data:
            # An explicitly supplied reference may be a view of its input.
            tensors['ver_output'] = self.verification_data['expected_output'].clone(
                memory_format=torch.contiguous_format,
            )
        return {'accuracy': float(accuracy)}

    def _bootstrap_slot_counts(self, hom_params) -> tuple[set, int, bool]:
        """The slot counts the pipeline bootstraps: the input n_slots of every Bootstrap and FusedBootstrap op and of a
        RingSwitch (which bootstraps the switched ciphertext at its own n_slots). With them, the most levels a
        FusedBootstrap runs after EvalMod, 0 without one, and whether one of these ops takes complex slots. All come
        from a trace of shapes only (it needs no modulus chain)."""
        slot_counts, fused_levels, complex_slots = set(), [0], [False]

        def record(op, inputs):
            if op.OP_TYPE in (HomOpType.Bootstrap, HomOpType.FusedBootstrap, HomOpType.RingSwitch):
                slot_counts.add(inputs[0].n_slots)
                complex_slots.append(inputs[0].is_complex)
            if op.OP_TYPE == HomOpType.FusedBootstrap:
                fused_levels.append(op.levels_after_eval_mod())

        self._serialize_pipeline_sections({}, hom_params, shapes_only=True, on_leaf_op=record)
        return slot_counts, max(fused_levels), any(complex_slots)

    def _serialize_modulus_chain(self, hom_params: HomParams) -> dict:
        """Serialize modulus-chain metadata into JSON-friendly lists."""
        mod_chain = getattr(hom_params, "mod_chain", None)
        if mod_chain is None:
            raise ValueError("hom_params.mod_chain is not initialized")
        return {
            "full_q_list_precision": [list(row) for row in mod_chain.full_q_list],
            "factors_per_row": [list(map(int, row)) for row in mod_chain.factors_per_row],
            "section_rows": {name: list(rows) for name, rows in mod_chain.section_rows.items()},
            "num_rows": int(mod_chain.num_rows),
            "max_num_cols": int(mod_chain.max_num_cols),
            "full_active_rows": mod_chain.full_active_rows.tolist(),
            "full_active_cols": mod_chain.full_active_cols.tolist(),
        }

    def serialize(self, hom_params) -> Tuple[bytes, bytes]:
        leaves = self.get_leaf_ops(sections=(PipeSec.HOM,))
        first_op = leaves[0] if leaves else None
        ring_switch_input = first_op is not None and first_op.OP_TYPE == HomOpType.RingSwitch
        if ring_switch_input:
            profile = bootstrap_precision(hom_params.low_precision_boot, hom_params.low_accuracy_boot)
            subring_n = 2 ** first_op.subring_preset.log_n
            if subring_n >= hom_params.n:
                raise ValueError(
                    f"HomRingSwitch requires an input ring (n={subring_n}) smaller than the destination ring "
                    f"(n={hom_params.n}).")
            hom_params.ring_switch_params = HomParams(
                full_q_list_precision=((profile.eval_mod_scale,),),
                preset=first_op.subring_preset,
                pt_scale=hom_params.pt_scale,
                decomposition_type=DecompositionType.BV,
                n_slots=None if hom_params.n_slots_is_default else hom_params.n_slots,
            )
            hom_params.num_init_rows = 0
        else:
            hom_params.ring_switch_params = None
        if hom_params.n_slots_is_default:
            hom_params.n_slots = (hom_params.ring_switch_params or hom_params).internal_n

        needs_boot = ring_switch_input or any(op.OP_TYPE in (HomOpType.Bootstrap, HomOpType.FusedBootstrap)
                                              for op in leaves)
        hom_params.boot_params = None
        if needs_boot:
            # the chain serves exactly the slot counts the pipeline bootstraps, which ops on the way may have changed
            # from the inputs' (e.g. HomSumSlots, HomMuxConv)
            slot_counts, fused_levels, complex_slots = self._bootstrap_slot_counts(hom_params)
            stc_primes = hom_params.boot_stc_primes
            if (hom_params.low_accuracy_boot and stc_primes is None
                    and supports_low_split(hom_params.full_q_list_precision, hom_params.pt_scale)):
                stc_primes = 2
            hom_params.boot_params = BootstrappingParams.for_slot_counts(
                hom_params.slim_boot, slot_counts, n=hom_params.n,
                low_accuracy=hom_params.low_accuracy_boot, hybrid=hom_params.decomposition_type == DecompositionType.HYBRID,
                low_precision=hom_params.low_precision_boot, fused_levels=fused_levels,
                pipeline_primes=sum(len(row) for row in hom_params.full_q_list_precision),
                full_q_list_precision=hom_params.full_q_list_precision, max_log_qp=hom_params.max_log_qp,
                stc_primes=stc_primes, complex_slots=complex_slots)
        hom_params.mod_chain = ModulusChain(hom_params)

        tensors = {}
        attributes_dict = {
            "input_is_complex":              self.input_is_complex,
            "custom_scales":                 self.custom_scales,
            "custom_n_slots":                self._resolved_custom_n_slots(hom_params),
            "primary_input_name":            self.primary_input_name,
            "input_shape":                   self.input_shape,
            "n_axis":                        self.n_axis,
            "client_preprocessing_data_b64": base64.b64encode(self.client_preprocessing_data).decode("ascii"),
            "skip_verification":             self.skip_verification,
            "verification_data":             self._serialize_verification_data(tensors),
            "modulus_chain":                 self._serialize_modulus_chain(hom_params),
            "pipeline_sections":             self._serialize_pipeline_sections(tensors, hom_params)
        }
        # the order the tracing above dropped the rows in
        hom_params.consumption_order = hom_params.mod_chain.traced_consumption_order()
        graph_bytes = json.dumps(attributes_dict).encode("utf-8")
        # safetensors has no complex dtype: complex tensors are stored as their real
        # view [..., 2] and listed in the metadata, which the loader uses to restore them
        complex_names = [name for name, t in tensors.items() if t.is_complex()]
        for name in complex_names:
            tensors[name] = torch.view_as_real(tensors[name].resolve_conj().contiguous())
        tensors_bytes = safetensors_save(tensors, metadata={"complex_tensors": json.dumps(complex_names)})

        return graph_bytes, tensors_bytes

    def save(self, path: Union[str, os.PathLike], hom_params):
        """Serialize pipeline into a zip file containing JSON graph + safetensors"""
        graph_bytes, tensor_bytes = self.serialize(hom_params)
        path = Path(path)
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(_GRAPH_FILENAME, graph_bytes)
            zf.writestr(_TENSORS_FILENAME, tensor_bytes)

    @classmethod
    def load(cls, source: Union[str, os.PathLike, BinaryIO]) -> Tuple[bytes, bytes]:
        with zipfile.ZipFile(source, "r") as zf:
            graph_bytes = zf.read(_GRAPH_FILENAME)
            tensor_bytes = zf.read(_TENSORS_FILENAME)
        return graph_bytes, tensor_bytes

    def get_leaf_ops(
            self,
            sections: Sequence[PipeSec] = tuple(PipeSec),
    ) -> list[HomOp]:
        section_ops = {
            PipeSec.CLIENT_PRE:  self.client_pre,
            PipeSec.HOM:         self.hom,
            PipeSec.CLIENT_POST: self.client_post,
        }

        leaves: list[HomOp] = []
        seen: set[int] = set()

        def collect(op: Optional[HomOp]) -> None:
            if op is None or id(op) in seen:
                return
            seen.add(id(op))

            if op.is_leaf_op():
                leaves.append(op)
                return

            children = op.ops if isinstance(op, ModuleListHomOp) else (
                value for value in vars(op).values() if isinstance(value, HomOp)
            )
            for child in children:
                collect(child)

        for section in sections:
            collect(section_ops[section])
        return leaves
