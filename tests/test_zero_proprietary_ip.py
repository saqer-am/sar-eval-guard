"""Automated patent firewall and zero-proprietary-IP repository scanner."""

import base64
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Base64-encoded forbidden identifiers (patent firewall, target sequences, local paths, AI markers)
_FORBIDDEN_B64: tuple[str, ...] = (
    "b2RkZmlsbQ==",
    "cWVx",
    "aG9kZ2U=",
    "cGFpcmZvcm1lcg==",
    "aHlkcmE=",
    "c3VwcG9ydC1sb28=",
    "c3VwcG9ydF9sb28=",
    "dG9iaXQ=",
    "bW9ycmlzb24=",
    "Ym9sdHptYW5uIHNjaHVy",
    "c3RhZ2UgZTY=",
    "c3RhZ2UgcDQ=",
    "c3RhZ2VfcDc=",
    "djNfZW5naW5l",
    "ZmluYWxfYXJjaGl0ZWN0dXJl",
    "YWx0aGVh",
    "ZmlyZSBzcGFyaw==",
    "ZmlyZSBlbWJlcg==",
    "ZmlyZSBmb3JnZQ==",
    "ZmlyZSBjb21wYXNz",
    "b3gycg==",
    "b3JleGlu",
    "N2wxdQ==",
    "bmhhYWdpbHRt",
    "YzpcdXNlcnNcc2FxZXI=",
    "cHJvamVjdCBsb2NhbA==",
    "Y28tYXV0aG9yZWQtYnk=",
    "cHVsc2U=",
    "YmFuZyBhbmQgZGF0aGFu",
)


def _iter_repo_files():
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "dist", "build"}
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.suffix.lower() in {".pyc", ".pyo", ".png", ".jpg", ".whl"}:
            continue
        yield path


def test_zero_proprietary_ip_across_entire_repository() -> None:
    forbidden_terms = [base64.b64decode(item).decode("utf-8") for item in _FORBIDDEN_B64]
    hits: list[str] = []

    for file_path in _iter_repo_files():
        text = file_path.read_text(encoding="utf-8", errors="ignore").lower()
        rel = file_path.relative_to(REPO_ROOT).as_posix()
        for term in forbidden_terms:
            if term in text:
                hits.append(f"{rel}: matched forbidden token")

    assert hits == [], f"Patent/IP firewall violations found: {hits}"
