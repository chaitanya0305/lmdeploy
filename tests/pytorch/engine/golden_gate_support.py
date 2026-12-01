"""Shared helpers for the W4A16 golden-gate suites.

Kept next to the gate tests so both the dense and the MoE gate read the same cache-only tokenizer resolution instead of
drifting apart.
"""

from __future__ import annotations


def cached_tokenizer_dir(repo_id: str) -> str | None:
    """Return the local HF snapshot path for ``repo_id``, or None.

    Cache-only: never downloads. Scans the HF cache the way
    ``snapshot_download(local_files_only=True)`` would, without importing
    a downloader that could reach the network.
    """
    import os as _os
    from pathlib import Path

    from huggingface_hub import constants

    cache_dir = Path(constants.HF_HUB_CACHE)
    repo_dir = cache_dir / f'models--{repo_id.replace("/", "--")}'
    if not repo_dir.is_dir():
        return None
    refs_main = repo_dir / 'refs' / 'main'
    snapshots = repo_dir / 'snapshots'
    if not snapshots.is_dir():
        return None
    if refs_main.is_file():
        revision = refs_main.read_text(encoding='utf-8').strip()
        snapshot = snapshots / revision
        if snapshot.is_dir() and (snapshot / 'tokenizer.json').is_file():
            return _os.fspath(snapshot)
    # No main ref (offline cache layouts vary): fall back to the newest
    # snapshot that carries a tokenizer.
    candidates = sorted((s for s in snapshots.iterdir() if (s / 'tokenizer.json').is_file()),
                        key=lambda p: p.stat().st_mtime)
    return _os.fspath(candidates[-1]) if candidates else None
