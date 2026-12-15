import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import lattica_fhe_core as fhe_core

from ..logging import log_status
from ..serialization.artifacts import ClientModel, ExtendedContext, ExtendedSecretKey
from ..serialization.in_process_tensor_transport import (
    activate_in_process_transport,
    materialize_native_outputs,
)
from ..serialization.tensors import deserialize_tensor, serialize_tensor
from .artifacts import QueryKey

_USE_IN_PROCESS_TENSOR_TRANSPORT = bool(
    getattr(fhe_core, "supports_in_process_tensor_transport_materialization", False)
)

if TYPE_CHECKING:
    from .worker import WorkerGateway

_ParsedKey = tuple[ClientModel, ExtendedContext, ExtendedSecretKey]


@dataclass(frozen=True, slots=True)
class EncryptedExecution:
    value: Any
    timings: dict[str, float]


class EncryptedQueryExecutor:
    """Execute the client-side portions of one encrypted query."""

    def __init__(self, worker: "WorkerGateway") -> None:
        self._worker = worker

    def execute(self, plaintext: Any, key: QueryKey) -> EncryptedExecution:
        timings: dict[str, float] = {}
        parsed_key = self._parse_key(key, timings)
        ciphertext = self._encrypt(plaintext, parsed_key, timings)

        log_status("sending encrypted data to worker for processing")
        started = time.perf_counter()
        encrypted_result = self._worker.execute_encrypted(ciphertext)
        timings["worker"] = time.perf_counter() - started

        return EncryptedExecution(self._decrypt(encrypted_result, parsed_key, timings), timings)

    def encrypt(self, plaintext: Any, key: QueryKey) -> bytes:
        """Preprocess and encrypt one query into the ciphertext the worker executes."""
        timings: dict[str, float] = {}
        return self._encrypt(plaintext, self._parse_key(key, timings), timings)

    def decrypt(self, encrypted_result: bytes, key: QueryKey) -> Any:
        """Decrypt and postprocess the worker's encrypted result."""
        timings: dict[str, float] = {}
        return self._decrypt(encrypted_result, self._parse_key(key, timings), timings)

    @staticmethod
    def _parse_key(key: QueryKey, timings: dict[str, float]) -> _ParsedKey:
        started = time.perf_counter()
        parsed_key = (
            ClientModel.from_bytes(key.client_model),
            ExtendedContext.from_bytes(key.context),
            ExtendedSecretKey.from_bytes(key.secret_key),
        )
        timings["serialization"] = time.perf_counter() - started
        return parsed_key

    def _encrypt(self, plaintext: Any, parsed_key: _ParsedKey, timings: dict[str, float]) -> bytes:
        model, context, secret_keys = parsed_key
        log_status("preparing client-side data")
        started = time.perf_counter()
        serialized_plaintext = serialize_tensor(
            plaintext, in_process=_USE_IN_PROCESS_TENSOR_TRANSPORT
        )
        if plaintext.is_complex() and not model.input_is_complex:
            raise ValueError(f"Expected a real query tensor before preprocessing. Received {plaintext.dtype}.")
        input_context, input_secret_key = self._select_input_key(context, secret_keys)
        timings["serialization"] += time.perf_counter() - started

        started = time.perf_counter()
        serialized_plaintext = fhe_core.apply_client_block(
            model.preprocess_block,
            input_context,
            serialized_plaintext,
        )
        timings["preprocessing"] = time.perf_counter() - started

        log_status("encrypting data for transmission")
        started = time.perf_counter()
        ciphertext = fhe_core.enc(
            input_context,
            (input_secret_key.crt_basis, input_secret_key.coefs_basis),
            (
                materialize_native_outputs(serialized_plaintext)
                if _USE_IN_PROCESS_TENSOR_TRANSPORT
                else serialized_plaintext
            ),
            True,
            model.external_axis,
            None,
            None,
        )
        timings["encryption"] = time.perf_counter() - started
        return ciphertext

    def _decrypt(self, encrypted_result: bytes, parsed_key: _ParsedKey, timings: dict[str, float]) -> Any:
        model, context, secret_keys = parsed_key
        log_status("decrypting result from worker")
        started = time.perf_counter()
        serialized_plaintext = fhe_core.dec(
            (
                activate_in_process_transport(context.context)
                if _USE_IN_PROCESS_TENSOR_TRANSPORT
                else context.context
            ),
            secret_keys.secret_key.coefs_basis,
            encrypted_result,
        )
        timings["decryption"] = time.perf_counter() - started

        log_status("postprocessing result on client")
        started = time.perf_counter()
        serialized_plaintext = fhe_core.apply_client_block(
            model.postprocess_block,
            context.context,
            serialized_plaintext,
        )
        timings["postprocessing"] = time.perf_counter() - started

        started = time.perf_counter()
        result = deserialize_tensor(serialized_plaintext)
        timings["serialization"] += time.perf_counter() - started
        return result

    @staticmethod
    def _select_input_key(context: ExtendedContext, secret_keys: ExtendedSecretKey):
        has_ring_context = context.ring_switch_context is not None
        has_ring_key = secret_keys.ring_switch_secret_key is not None
        if has_ring_context != has_ring_key:
            raise ValueError(
                "Invalid query key: ring switch context and secret key must either both be present or both be absent"
            )
        if has_ring_context:
            assert context.ring_switch_context is not None
            assert secret_keys.ring_switch_secret_key is not None
            return context.ring_switch_context, secret_keys.ring_switch_secret_key
        return context.context, secret_keys.secret_key
