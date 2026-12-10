"""The committed confirmatory sums and manifests, read from the repository only."""

from __future__ import annotations

import hashlib
from pathlib import Path

from terraroute.study import confirmatory

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CONFIRMATORY = DATA / "confirmatory"
SUMS = CONFIRMATORY / "SHA256SUMS"
MANIFESTS = CONFIRMATORY / "manifests"

SORTED_KEYS_SHA256 = "6580ad1aa0427a1247f748340f5b3b2348a718e21a884fa4d6bbe5dc774b4510"


def _sums() -> dict[str, str]:
    document, manifest = confirmatory._verified(
        DATA / "preregistration", DATA / "estates", DATA / "holdout"
    )
    exports = confirmatory.available_exports(document, manifest, DATA / "preregistration")
    return confirmatory.read_sums(SUMS, exports)


def test_the_committed_sums_hold_the_180_keys_of_the_available_exports():
    assert len(_sums()) == 180


def test_the_sorted_keys_have_the_pinned_digest():
    text = "".join(f"{key}\n" for key in sorted(_sums()))
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == SORTED_KEYS_SHA256


def test_each_committed_manifest_equals_its_line_in_the_sums():
    sums = _sums()
    found = sorted(p for p in MANIFESTS.rglob("*") if p.is_file())
    assert all(p.name == "manifest.json" for p in found)
    assert len(found) == 45
    expected = {key for key in sums if key.endswith("/manifest.json")}
    assert {p.relative_to(MANIFESTS).as_posix() for p in found} == expected
    for path in found:
        rel = path.relative_to(MANIFESTS).as_posix()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sums[rel], rel


def test_the_folder_holds_only_the_kept_names():
    assert {p.name for p in CONFIRMATORY.iterdir()} <= set(confirmatory._KEPT)
