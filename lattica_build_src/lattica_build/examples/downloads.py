"""Files that the examples download in place of shipping them."""
from pathlib import Path

import torch


def fetch(url: str, sha256: str) -> Path:
    """The file at `url` as a local file, downloaded once into torch.hub's cache. A download whose SHA-256 is not
    `sha256` is refused."""
    path = Path(torch.hub.get_dir()) / "lattica_build" / url.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(path), hash_prefix=sha256, progress=False)
    return path
