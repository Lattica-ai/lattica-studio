import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import lattica_fhe_core as fhe_core

from ..logging import QUERY_THEME, OperationLog, log_info, log_size_info
from ..serialization.artifacts import ExtendedContext, ExtendedSecretKey
from ..serialization.in_process_tensor_transport import materialize_native_outputs
from ..serialization.tensors import serialize_tensor
from .artifacts import QueryKey

if TYPE_CHECKING:
    import torch

    from ..transport.backend import BackendAPI
    from .worker import WorkerGateway


class EncryptedDataAPI:
    """Encrypt and upload encrypted data used by a query pipeline."""

    def __init__(self, http: "BackendAPI", worker: "WorkerGateway") -> None:
        self._http = http
        self._worker = worker

    def encrypt(
        self,
        data: Mapping[str, "torch.Tensor"] | Iterable[Mapping[str, "torch.Tensor"]],
        path: str | Path,
        *,
        key: QueryKey,
    ) -> Path:
        """Encrypt custom inputs into a ZIP archive.

        For multiple GPUs, pass one dictionary per device in deployment order.
        """
        path = Path(path)
        context = ExtendedContext.from_bytes(key.context).context
        secret_key = ExtendedSecretKey.from_bytes(key.secret_key).secret_key
        single = isinstance(data, Mapping)
        partitions = iter((data,) if single else data)

        def write_next_partition(archive: zipfile.ZipFile, device: int) -> bool:
            inputs = next(partitions, None)
            if inputs is None:
                return False
            suffix = "" if single else f"_device{device}"
            for name, tensor in inputs.items():
                # Pass the plaintext by reference so it can exceed protobuf's 2 GiB limit.
                plaintext = serialize_tensor(tensor, in_process=True)
                ciphertext = fhe_core.enc(
                    context,
                    (secret_key.crt_basis, secret_key.coefs_basis),
                    materialize_native_outputs(plaintext),
                    custom_state_name=name,
                )
                archive.writestr(f"{name}{suffix}.bin", ciphertext)
            return True

        with OperationLog("encrypting custom data", theme=QUERY_THEME):
            with zipfile.ZipFile(path, "w") as archive:
                device = 0
                while write_next_partition(archive, device):
                    device += 1
            log_size_info("encrypted data", path.stat().st_size)
        return path

    def upload(self, path: str | Path) -> None:
        path = Path(path)
        with OperationLog("uploading encrypted data", theme=QUERY_THEME):
            self._upload_file(path)
        if not self._http.is_worker_up():
            log_info("encrypted data will load on the first query after the worker starts")
            return
        with OperationLog("loading encrypted data", theme=QUERY_THEME):
            self._worker.load_encrypted_data()

    def _upload_file(self, path: Path) -> None:
        self._http.upload_file_and_alert(
            str(path),
            endpoint="api/token/get_custom_data_upload_url",
        )
