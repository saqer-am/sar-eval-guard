"""Scan tracked paths and contents without storing plaintext identifiers."""

from collections.abc import Iterator
import hashlib
import os
from pathlib import Path
import re
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_DIGESTS = {
    "9f84ca4b2b2cedf890a56f41ca0ced864e380ee53b79f14bb52a147ece9c11f7",
    "ee77b50681a109dc4bc03983a58296e1f888043664a2b99f9c466d6da0f3af8a",
    "c1357b9e49bc86890b1cc6792c66368d6be6af416a190fcc7dd46761c33ea26f",
    "e12f5882cf097f1c8974c7f66da3ade0211a640356b6c31084f6768671e8945e",
    "9e1e64ad142e98195ab782f70902efd977ac45587bac1b8aec274cfca2d1d3ae",
    "bcd2d8ff879075d78f74e46768adc23c9bca233eaa03c362aab7574153718287",
    "6aa8badfa948eec6a15c0c32d86b5525d8c4bfa7a8c3c4ef7139fa8bca53bfdb",
    "90b5e3adbfa770aeb64bc364af16015412bf469b8d4775d6c3def190c82d65fb",
    "70a6b9da08daefaccd843476974ed45e2afb78308c6cbf79b9cce893f5120a79",
    "99503b1e3ebff30468b072ce94eed39d083f494a2e5f54a4a012cf4fd594ee57",
    "a4096bfab010b85cf7067c2fb14abcb31900ce4592c31e3dd3b21de1323ccbaa",
    "fb187e4713637e1f79c48d2b2b5ea5fe29e034f6144ce0ece23de43391355ac8",
    "70d18fb3033944621d6cf642f4a143276146afbf1d419f633241cca30a444bfe",
    "69d432c16e7524532932dba60ba0efe280a2ef4c822788bec3117600908a8ef7",
    "c130bbdc4a8c1baaee1f4d452eade4c8436cef8a4652dbed3cf40dc7733fd247",
    "e411119e3f4b1afdc4e6a9584ed9e6d136e6933f4acaf1b31dbc080a0680322f",
    "0daca6d53521091e95777fc999c5c50fcae3c0866d30abe8e30735c8f1e45820",
    "945003162c236345352a083163d292843b7e8569e0bdc60f91d47ab0ecb95005",
    "3ac68919d3916019bd959a7c6e3ba4062008013b6588d388f0151858a89a21c0",
    "86ca0d2217240599a941743e81a588e73ae3720ee5c4292ebb53551620b9cbb9",
    "c6fcb584e40d871eef33dacba2fc277da8dbe00e87a8e16bfa5332c5de5bdc91",
    "2aada1568392d7b209f6cd5bcfa5e90fc6206f1ca0705accf285208e6967a1f4",
    "b71762656ad89706eceeed37fa5856c9e025a831199732191a0ddd185047c65a",
    "de7d5522d379fad866108f04996459b12fd3ed958f8e5c8dcd91ef23d60ceff9",
    "22d54a86bd50c765c4b0f71385a9226a0f439ecc68e877ec8e2815b8fa6309e6",
    "89ec6fa8450bcb40488c1d5d370aee3977613c71d2dc3d5826cd087d3b909084",
    "4d424a4fcf65deb789c48add8e7f95057f6ff6d18193110cda5b9ba5d94d90c2",
    "28df9f1d11a5742702d8122cd819167d2d5c7aec9c061c71ce221f8cbb95dd48",
    "b828c1a1f815e7efa17a506c93716cc9a9ad3dd5ddcd2a499b03602563dda6d7",
}


def _iter_repo_files() -> Iterator[Path]:
    """Walk source archives and Docker copies that lack a Git index."""
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "dist", "build"}
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.endswith(".egg-info")]
        for name in files:
            yield Path(root) / name


def _tracked_files() -> Iterator[Path]:
    try:
        listing = subprocess.check_output(
            ["git", "ls-files", "-z"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError):
        yield from _iter_repo_files()
        return
    for name in listing.split(b"\0"):
        if name:
            yield REPO_ROOT / os.fsdecode(name)


def _ngrams(text: str) -> Iterator[str]:
    # Keep the original delimiters in drive paths as well as matching word boundaries.
    normalized = re.sub(r"[\\/]+", r"\\", " ".join(text.casefold().split()))
    words = list(re.finditer(r"[a-z0-9]+", normalized))
    for i, first in enumerate(words):
        yield first.group()
        for size in (2, 3):
            if i + size > len(words):
                break
            group = words[i : i + size]
            yield normalized[first.start() : group[-1].end()]
            yield " ".join(word.group() for word in group)


def _has_hit(text: str, digests: set[str]) -> bool:
    return any(
        hashlib.sha256(f"sar-guard-ip-v2|{ngram}".encode("utf-8")).hexdigest() in digests
        for ngram in _ngrams(text)
    )


def test_synthetic_digest_detects_normalized_words_and_paths() -> None:
    synthetic = {
        hashlib.sha256(f"sar-guard-ip-v2|{term}".encode("utf-8")).hexdigest()
        for term in ("copper maple leaf", r"samples\maple")
    }
    assert _has_hit("Example: COPPER_maple  leaf.", synthetic)
    assert _has_hit("Samples/Maple/notes.txt", synthetic)
    assert not _has_hit("copper maple leaflet", synthetic)


def test_zero_proprietary_ip_across_entire_repository() -> None:
    hits: list[str] = []
    for path in _tracked_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        if _has_hit(rel, _FORBIDDEN_DIGESTS):
            hits.append(f"{rel}: path")
        if path.is_symlink() or not path.is_file() or path.suffix.lower() in {
            ".pyc", ".pyo", ".png", ".jpg", ".whl"
        }:
            continue
        if _has_hit(path.read_text(encoding="utf-8", errors="ignore"), _FORBIDDEN_DIGESTS):
            hits.append(f"{rel}: contents")
    assert not hits, f"Repository scan found matches in {hits}"
