"""The encrypted query, the custom-data encryption, the key generation and the file upload as separate steps."""
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
import torch

from lattica_query import QueryInitialization, QueryToken, TokenIdentity
from lattica_query.client import encrypted_data as encrypted_data_module
from lattica_query.client import executor as executor_module
from lattica_query.client import keys as keys_module
from lattica_query.client.artifacts import QueryKey
from lattica_query.client.encrypted_data import EncryptedDataAPI
from lattica_query.client.keys import KeysAPI
from lattica_query.client.query import QueryAPI
from lattica_query.errors import HTTPResponseError
from lattica_query.logging import QUERY_THEME
from lattica_query.serialization.generated import hom_op_pb2
from lattica_query.serialization.tensors import deserialize_tensor, serialize_tensor
from lattica_query.storage.key_store import load_key_bundle
from lattica_query.transport import backend as backend_module
from lattica_query.transport.backend import BackendAPI
from lattica_query.transport.settings import ClientInfo

KEY = QueryKey(context=b"context", secret_key=b"secret", client_model=b"model")


def _fake_key_artifacts(monkeypatch, module):
    """The parsed key: no ring switch, so the query is encrypted with the primary context and secret key."""
    context = SimpleNamespace(context=b"primary context", ring_switch_context=None)
    secret_key = SimpleNamespace(crt_basis=b"crt", coefs_basis=b"coefs")
    secret_keys = SimpleNamespace(secret_key=secret_key, ring_switch_secret_key=None)
    monkeypatch.setattr(module.ExtendedContext, "from_bytes", staticmethod(lambda _: context))
    monkeypatch.setattr(module.ExtendedSecretKey, "from_bytes", staticmethod(lambda _: secret_keys))


@pytest.fixture
def fake_query_core(monkeypatch):
    """fhe_core for queries: encryption serializes the plaintext into the ciphertext, decryption reads it back."""
    model = SimpleNamespace(
        preprocess_block=b"preprocess", postprocess_block=b"postprocess", external_axis=None, input_is_complex=False,
    )
    monkeypatch.setattr(executor_module, "_USE_IN_PROCESS_TENSOR_TRANSPORT", False)
    monkeypatch.setattr(executor_module.ClientModel, "from_bytes", staticmethod(lambda _: model))
    _fake_key_artifacts(monkeypatch, executor_module)
    monkeypatch.setattr(executor_module.fhe_core, "apply_client_block", lambda _block, _context, pt: pt)
    monkeypatch.setattr(executor_module.fhe_core, "enc", lambda _context, _sk, pt, *_args: b"ct:" + pt)
    monkeypatch.setattr(executor_module.fhe_core, "dec", lambda _context, _sk, ct: ct[len(b"ct:"):])


class FakeQueryWorker:
    """Runs the model as the identity on the ciphertext and reports a server timing."""

    def __init__(self):
        self.ciphertexts = []
        self.last_timing = SimpleNamespace(server_header="")

    def execute_encrypted(self, ciphertext):
        self.ciphertexts.append(ciphertext)
        self.last_timing = SimpleNamespace(server_header="instance;dur=50, worker;dur=30")
        return ciphertext


def test_query_steps_compose_to_encrypted(fake_query_core):
    worker = FakeQueryWorker()
    query = QueryAPI(worker)
    plaintext = torch.arange(6, dtype=torch.float64)

    ciphertext = query.encrypt(plaintext, key=KEY)
    assert not worker.ciphertexts  # encrypting is local
    encrypted_result = query.execute(ciphertext)
    torch.testing.assert_close(query.decrypt(encrypted_result, key=KEY), plaintext)

    assert query.last_server_timing == pytest.approx({"instance": 0.02, "worker": 0.03})
    torch.testing.assert_close(query.encrypted(plaintext, key=KEY), plaintext)
    assert worker.ciphertexts == [ciphertext, ciphertext]


def test_execute_rejects_an_empty_ciphertext():
    with pytest.raises(ValueError):
        QueryAPI(FakeQueryWorker()).execute(b"")


@pytest.mark.parametrize("num_devices", [1, 2])
def test_encrypt_custom_data_writes_one_entry_per_input(monkeypatch, tmp_path, num_devices):
    _fake_key_artifacts(monkeypatch, encrypted_data_module)
    calls = []

    def enc(context, secret_key, pt, *, custom_state_name):
        # the packing of each input comes from the context
        calls.append((context, secret_key, custom_state_name))
        return b"ct:" + serialize_tensor(deserialize_tensor(pt))

    monkeypatch.setattr(encrypted_data_module.fhe_core, "enc", enc)
    partitions = [
        {"db": torch.ones(2, 3) + i, "payloads": torch.arange(4.0) + i}
        for i in range(num_devices)
    ]
    data = partitions[0] if num_devices == 1 else partitions

    path = EncryptedDataAPI(http=None, worker=None).encrypt(data, tmp_path / "custom.zip", key=KEY)

    assert calls == [
        (b"primary context", (b"crt", b"coefs"), "db"),
        (b"primary context", (b"crt", b"coefs"), "payloads"),
    ] * num_devices
    with zipfile.ZipFile(path) as archive:
        assert len(archive.namelist()) == 2 * num_devices
        for index, inputs in enumerate(partitions):
            suffix = "" if num_devices == 1 else f"_device{index}"
            for name, tensor in inputs.items():
                entry = archive.read(f"{name}{suffix}.bin")
                torch.testing.assert_close(deserialize_tensor(entry[len(b"ct:"):]), tensor)


class FakeKeysBackend:
    """The backend and the worker of key registration; fetching the initialization is not expected."""

    def __init__(self):
        self.uploads = []
        self.preprocessed = 0

    def upload_file_and_alert(self, path, *, endpoint):
        self.uploads.append(endpoint)

    def is_worker_up(self):
        return True

    def preprocess_evaluation_key(self):
        self.preprocessed += 1

    def fetch_initialization(self):
        raise AssertionError("the initialization was given")


def test_generate_without_registration_then_ensure_registers(monkeypatch, tmp_path):
    monkeypatch.setattr(
        keys_module.fhe_core, "generate_key", lambda client_model, context: (b"secret:" + context, b"evaluation"),
    )
    backend = FakeKeysBackend()
    keys = KeysAPI(QueryToken("credential", identity=TokenIdentity("token-id")), backend, backend)
    path = tmp_path / "key"

    key = keys.generate(path, initialization=QueryInitialization(b"context", b"model"), register=False)
    assert key == QueryKey(context=b"context", secret_key=b"secret:context", client_model=b"model")
    assert not backend.uploads
    assert not load_key_bundle(path).evaluation_key_uploaded
    assert keys.secret_key_path(path).read_bytes() == b"secret:context"
    assert keys.evaluation_key_path(path).read_bytes() == b"evaluation"

    assert keys.ensure(path) == key
    assert backend.uploads == ["api/token/get_pk_upload_url"] and backend.preprocessed == 1
    assert load_key_bundle(path).evaluation_key_uploaded

    keys.ensure(path)  # already registered
    assert len(backend.uploads) == 1


def test_fetched_initialization_is_expanded(monkeypatch):
    full = hom_op_pb2.ClientData(serialized_extended_context=b"context", serialized_model=b"model").SerializeToString()
    calls = []

    def expand(data, include_keygen):
        calls.append((data, include_keygen))
        return full

    # Replace expand_client_data with a fake that records its arguments.
    monkeypatch.setattr(keys_module.fhe_core, "expand_client_data", expand, raising=False)
    worker = SimpleNamespace(fetch_initialization=lambda: b"compact")
    keys = KeysAPI(QueryToken("credential", identity=TokenIdentity("token-id")), None, worker)

    initialization = keys.fetch_initialization()

    assert calls == [(b"compact", True)]
    assert initialization == QueryInitialization(b"context", b"model")


class PartStorage(BaseHTTPRequestHandler):
    """Storage for the parts of an upload: keeps each part and answers with an ETag. Part 2 fails a set number of times."""

    protocol_version = "HTTP/1.1"
    parts: dict[int, bytes] = {}
    failures_left = 0

    def do_PUT(self):
        number = int(self.path[-1])
        body = self.rfile.read(int(self.headers["Content-Length"]))
        fails = number == 2 and PartStorage.failures_left > 0
        if fails:
            PartStorage.failures_left -= 1
        else:
            PartStorage.parts[number] = body
        self.send_response(500 if fails else 200)
        self.send_header("ETag", f'"etag-{number}"')
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.mark.parametrize("failures, uploaded", [(0, True), (2, True), (3, False)])
def test_upload_in_parts_resends_a_failed_part(monkeypatch, tmp_path, failures, uploaded):
    data = bytes(range(256)) * 1000  # 256,000 bytes: two full parts and a shorter one
    path = tmp_path / "evaluation_key"
    path.write_bytes(data)
    monkeypatch.delenv("LATTICA_RUN_MODE", raising=False)
    monkeypatch.setattr(backend_module, "_PART_READ_BLOCK", 30_000)  # several blocks per part
    monkeypatch.setattr(backend_module.time, "sleep", lambda _seconds: None)
    PartStorage.parts, PartStorage.failures_left = {}, failures
    storage = ThreadingHTTPServer(("127.0.0.1", 0), PartStorage)
    threading.Thread(target=storage.serve_forever, daemon=True).start()
    calls = []

    def call(endpoint, parameters=None):
        calls.append((endpoint, parameters))
        if endpoint == "api/files/upload_complete":
            return "Success"
        part_urls = [f"http://127.0.0.1:{storage.server_port}/part/{number}" for number in (1, 2, 3)]
        return {"s3Key": "account-data/pks/token-id", "uploadId": "upload-1", "partSize": 100_000, "partUrls": part_urls}

    http = BackendAPI("token", client_info=ClientInfo("lattica-query", "0"), theme=QUERY_THEME)
    monkeypatch.setattr(http, "call", call)
    try:
        if uploaded:
            http.upload_file_and_alert(str(path), endpoint="api/token/get_pk_upload_url")
        else:
            with pytest.raises(HTTPResponseError):
                http.upload_file_and_alert(str(path), endpoint="api/token/get_pk_upload_url")
    finally:
        storage.shutdown()
        storage.server_close()

    assert calls[0] == ("api/token/get_pk_upload_url", {"fileSize": len(data)})
    if uploaded:
        assert b"".join(PartStorage.parts[number] for number in (1, 2, 3)) == data
        assert calls[1][1] == {
            "s3Key": "account-data/pks/token-id",
            "initContextParams": None,
            "uploadId": "upload-1",
            "etags": ['"etag-1"', '"etag-2"', '"etag-3"'],
        }
    else:
        assert len(calls) == 1  # the backend is not told about an upload that failed
