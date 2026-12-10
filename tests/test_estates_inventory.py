"""Tests for data/estates/inventory.sh with a stub gcloud: no network, no bucket."""

from __future__ import annotations

import base64
import hashlib
import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "data" / "estates" / "inventory.sh"
BUCKET = "gs://av-terraroute-capstone-data"
KEYS = {"tier-a": "tier-a", "mrms-carolina-coast": "mrms/carolina-coast"}

# Reads its standard input to the end before printing, as a gcloud prompt would.
STUB = """#!/usr/bin/env bash
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
printf '%s\\n' "$*" >> "$here/calls.log"
if [[ "$1 $2 $3" != "storage objects list" ]]; then
  exit 64
fi
cat > /dev/null
tag="${4#*/estates/}"
tag="${tag%/\\*\\*}"
tag="${tag//\\//-}"
if [[ -e "$here/fail-$tag" ]]; then
  exit 1
fi
cat "$here/listing-$tag"
"""


def b64_md5(data: bytes) -> str:
    return base64.b64encode(hashlib.md5(data).digest()).decode()


class Rig:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.estates = root / "estates"
        self.bin = root / "bin"
        self.estates.mkdir(parents=True)
        self.bin.mkdir()
        shutil.copy(SCRIPT, self.estates / "inventory.sh")
        (self.estates / "manifests").mkdir()
        self.manifests = {}
        sums = []
        for key in KEYS:
            body = f'{{"export": "{key}"}}\n'.encode()
            self.manifests[key] = body
            (self.estates / "manifests" / f"{key}.manifest.json").write_bytes(body)
            sums.append(f"{hashlib.sha256(body).hexdigest()}  manifests/{key}.manifest.json\n")
        (self.estates / "SHA256SUMS").write_text("".join(sums))
        stub = self.bin / "gcloud"
        stub.write_text(STUB)
        stub.chmod(0o755)
        self.listings = {}
        for key, path in KEYS.items():
            self.listings[key] = [
                (f"estates/{path}/manifest.json", len(self.manifests[key]), 1001,
                 "crcM", b64_md5(self.manifests[key])),
                (f"estates/{path}/labels.arrow", 5000, 1002, "crcL", "bGFiZWxz"),
                (f"estates/{path}/pairs/b.nc", 700, 1003, "crcB", "YmJi"),
                (f"estates/{path}/pairs/a.nc", 300, 1004, "crcA", ""),
            ]
            self.publish(key)

    def publish(self, key: str, order: list[int] | None = None) -> None:
        rows = self.listings[key]
        rows = [rows[i] for i in order] if order else rows
        text = "".join("\t".join(str(f) for f in row) + "\n" for row in rows)
        (self.bin / f"listing-{key}").write_text(text)

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}"}
        return subprocess.run(
            ["bash", str(self.estates / "inventory.sh"), *args],
            capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, check=False,
        )

    def calls(self) -> list[str]:
        log = self.bin / "calls.log"
        return log.read_text().splitlines() if log.exists() else []

    def clear_calls(self) -> None:
        (self.bin / "calls.log").unlink(missing_ok=True)

    def expected(self) -> dict[str, str]:
        """OBJECTS.tsv and each objects/<export>.tsv as the script must write them."""
        files, lines = {}, ["export\tobjects\tbytes\tlisting_sha256"]
        for key, path in sorted(KEYS.items()):
            rows = sorted(
                "\t".join([r[0].removeprefix(f"estates/{path}/"), *(str(f) for f in r[1:])])
                for r in self.listings[key]
            )
            body = "".join(row + "\n" for row in rows)
            files[f"objects/{key}.tsv"] = body
            size = sum(r[1] for r in self.listings[key])
            digest = hashlib.sha256(body.encode()).hexdigest()
            lines.append(f"{key}\t{len(rows)}\t{size}\t{digest}")
        files["OBJECTS.tsv"] = "\n".join(lines) + "\n"
        return files


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path / "rig")


def snapshot(directory: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(directory)): p.read_bytes()
        for p in sorted(directory.rglob("*")) if p.is_file()
    }


def test_write_records_counts_bytes_and_digests(rig: Rig, tmp_path: Path) -> None:
    out = tmp_path / "inv"
    result = rig.run("write", str(out))
    assert result.returncode == 0, result.stderr
    expected = rig.expected()
    assert {k: v.encode() for k, v in expected.items()} == snapshot(out)
    assert result.stdout.startswith(expected["OBJECTS.tsv"])
    assert "total objects: 8\n" in result.stdout
    digest = hashlib.sha256(expected["OBJECTS.tsv"].encode()).hexdigest()
    assert f"OBJECTS.tsv sha256: {digest}" in result.stdout
    # The empty MD5 of the composite object stays as an empty last field.
    assert "a.nc\t300\t1004\tcrcA\t\n" in expected["objects/tier-a.tsv"]
    assert "a.nc\t300\t1004\tcrcA\t\n" in (out / "objects" / "tier-a.tsv").read_text()


def test_write_lists_every_export_although_gcloud_reads_stdin(rig: Rig, tmp_path: Path) -> None:
    result = rig.run("write", str(tmp_path / "inv"))
    assert result.returncode == 0, result.stderr
    assert len(rig.calls()) == len(KEYS)
    assert sorted(p.name for p in (tmp_path / "inv" / "objects").iterdir()) == [
        "mrms-carolina-coast.tsv", "tier-a.tsv",
    ]


def test_stub_sees_only_the_two_object_listings(rig: Rig, tmp_path: Path) -> None:
    assert rig.run("write", str(tmp_path / "inv")).returncode == 0
    assert rig.run("verify", str(tmp_path / "inv")).returncode == 0
    calls = rig.calls()
    assert len(calls) == 4
    for call in calls:
        assert call.startswith("storage objects list ")
    urls = {call.split()[3] for call in calls}
    assert urls == {f"{BUCKET}/estates/tier-a/**", f"{BUCKET}/estates/mrms/carolina-coast/**"}


def test_write_gives_the_same_bytes_for_a_shuffled_listing(rig: Rig, tmp_path: Path) -> None:
    assert rig.run("write", str(tmp_path / "one")).returncode == 0
    for key in KEYS:
        order = list(range(4))
        random.Random(7).shuffle(order)
        rig.publish(key, order)
    assert rig.run("write", str(tmp_path / "two")).returncode == 0
    assert snapshot(tmp_path / "one") == snapshot(tmp_path / "two")


def test_second_write_is_refused_without_calling_gcloud(rig: Rig, tmp_path: Path) -> None:
    out = tmp_path / "inv"
    assert rig.run("write", str(out)).returncode == 0
    first = snapshot(out)
    rig.clear_calls()
    rig.listings["tier-a"][1] = ("estates/tier-a/labels.arrow", 5000, 9999, "crcL", "bGFiZWxz")
    rig.publish("tier-a")
    result = rig.run("write", str(out))
    assert result.returncode == 1
    assert "written once" in result.stderr
    assert rig.calls() == []
    assert snapshot(out) == first


def test_verify_passes_on_the_same_listing(rig: Rig, tmp_path: Path) -> None:
    out = tmp_path / "inv"
    assert rig.run("write", str(out)).returncode == 0
    result = rig.run("verify", str(out))
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"verified: 8 objects in 2 recorded exports match {out}\n"


def change_generation(rows: list[tuple]) -> None:
    rows[1] = (*rows[1][:2], 2002, *rows[1][3:])


def add_object(rows: list[tuple]) -> None:
    rows.append(("estates/tier-a/pairs/c.nc", 10, 1005, "crcC", "Y2Nj"))


def remove_object(rows: list[tuple]) -> None:
    del rows[2]


@pytest.mark.parametrize("change", [change_generation, add_object, remove_object])
def test_verify_exits_1_on_a_change(rig: Rig, tmp_path: Path, change) -> None:
    out = tmp_path / "inv"
    assert rig.run("write", str(out)).returncode == 0
    change(rig.listings["tier-a"])
    rig.publish("tier-a")
    result = rig.run("verify", str(out))
    assert result.returncode == 1
    assert "CHANGED" in result.stderr


def test_manifest_md5_mismatch_exits_1_and_writes_nothing(rig: Rig, tmp_path: Path) -> None:
    (rig.estates / "manifests" / "tier-a.manifest.json").write_text("edited\n")
    out = tmp_path / "inv"
    result = rig.run("write", str(out))
    assert result.returncode == 1
    assert "MD5" in result.stderr
    assert not out.exists()


def test_second_manifest_deeper_in_the_listing_exits_1(rig: Rig, tmp_path: Path) -> None:
    body = rig.manifests["tier-a"]
    rig.listings["tier-a"].append(
        ("estates/tier-a/build2/manifest.json", len(body), 1006, "crcN", b64_md5(body))
    )
    rig.publish("tier-a")
    out = tmp_path / "inv"
    result = rig.run("write", str(out))
    assert result.returncode == 1
    assert "exactly one manifest.json" in result.stderr
    assert not out.exists()


def test_gcloud_failure_on_the_second_export_writes_nothing(rig: Rig, tmp_path: Path) -> None:
    (rig.bin / "fail-mrms-carolina-coast").write_text("")
    out = tmp_path / "inv"
    result = rig.run("write", str(out))
    assert result.returncode != 0
    assert len(rig.calls()) == 2
    assert not out.exists()


def test_unknown_key_exits_1(rig: Rig, tmp_path: Path) -> None:
    with (rig.estates / "SHA256SUMS").open("a") as sums:
        sums.write(f"{'0' * 64}  manifests/gpm-somewhere.manifest.json\n")
    out = tmp_path / "inv"
    result = rig.run("write", str(out))
    assert result.returncode == 1
    assert "unknown export" in result.stderr
    assert not out.exists()


def test_name_outside_the_export_prefix_exits_1(rig: Rig, tmp_path: Path) -> None:
    rig.listings["tier-a"].append(("estates/tier-a-other/x.nc", 1, 1, "crcX", "eA=="))
    rig.publish("tier-a")
    out = tmp_path / "inv"
    result = rig.run("write", str(out))
    assert result.returncode == 1
    assert not out.exists()


def test_verify_on_an_empty_directory_exits_2(rig: Rig, tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    result = rig.run("verify", str(empty))
    assert result.returncode == 2
    assert "no inventory in" in result.stderr
    assert rig.calls() == []


@pytest.mark.parametrize("args", [(), ("write",), ("verify",), ("list", "somewhere")])
def test_usage_error_exits_2(rig: Rig, args: tuple[str, ...]) -> None:
    result = rig.run(*args)
    assert result.returncode == 2
    assert "usage:" in result.stderr
    assert rig.calls() == []
