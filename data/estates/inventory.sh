#!/usr/bin/env bash
# Object inventory of the estate exports that SHA256SUMS records (the frozen copy).
#
#   bash inventory.sh write DIR    list the bucket and write DIR/OBJECTS.tsv and DIR/objects/
#   bash inventory.sh verify DIR   list the bucket again and compare with DIR; exit 1 on any
#                                  change, exit 2 if DIR holds no inventory
#
# Run from any machine with gcloud and read access to the bucket (Cloud Shell or the
# Workbench instance). It lists object metadata only and downloads nothing. The bucket is a
# constant: there is no override.
#
# Each line of objects/<export>.tsv is one object: its path inside the export, size in
# bytes, GCS generation, CRC32C and MD5 (base64, as GCS reports them; MD5 is empty for a
# composite object). The generation changes whenever an object is rewritten, even with the
# same bytes, so a passing verify means no object was added, removed or rewritten.
# OBJECTS.tsv holds one line per export: the export, its object count, its bytes, and the
# SHA-256 of its objects/<export>.tsv.
#
# Each listing must hold exactly one object ending in manifest.json, at the top of the
# export, whose MD5 equals the MD5 of the committed manifests/<export>.manifest.json. That
# ties each listed prefix to the committed manifest, and so to the build.
#
# `objects list` returns live and noncurrent versions. The data bucket is not versioned
# (infra/gcp/main.tf), so today that is live objects only. If versioning is ever turned on,
# a rewrite adds a line and verify fails, which is the safe direction.
set -euo pipefail
export LC_ALL=C

readonly BUCKET="gs://av-terraroute-capstone-data"
mode="${1:-}"
dir="${2:-}"
if [[ -z "$mode" || -z "$dir" || ( "$mode" != write && "$mode" != verify ) ]]; then
  echo "usage: bash inventory.sh write|verify DIR" >&2
  exit 2
fi

for tool in gcloud awk sort diff sha256sum md5sum base64 od tr grep; do
  if ! command -v "$tool" > /dev/null 2>&1; then
    echo "missing tool: $tool" >&2
    exit 2
  fi
done

if [[ "$mode" == write ]]; then
  if [[ -e "$dir/OBJECTS.tsv" || -e "$dir/objects" ]]; then
    echo "$dir already holds an inventory; it is written once" >&2
    exit 1
  fi
elif [[ ! -f "$dir/OBJECTS.tsv" || ! -d "$dir/objects" ]]; then
  echo "no inventory in $dir" >&2
  exit 2
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# The exports are the ones SHA256SUMS records, one per manifest: tier-a.manifest.json is
# estates/tier-a; <estate>-<region>.manifest.json is estates/<estate>/<region>. Anything
# else under estates/ (a later confirmatory build, for one) is not part of this inventory.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$tmp/out/objects"
total=0
listed=0
expected="$(grep -c . "$here/SHA256SUMS" || true)"
while read -r _ recorded; do
  if [[ -z "$recorded" ]]; then
    continue
  fi
  key="$(basename "$recorded" .manifest.json)"
  if [[ "$recorded" != "manifests/$key.manifest.json" || "$key" == *[!a-z0-9-]* ]]; then
    echo "unknown export in SHA256SUMS: $recorded" >&2
    exit 1
  fi
  case "$key" in
    tier-a) path="tier-a" ;;
    mrms-?* | imerg-?*) path="${key%%-*}/${key#*-}" ;;
    *)
      echo "unknown export in SHA256SUMS: $recorded" >&2
      exit 1
      ;;
  esac
  if [[ ! -f "$here/$recorded" ]]; then
    echo "no committed manifest: $recorded" >&2
    exit 1
  fi
  gcloud storage objects list "$BUCKET/estates/$path/**" \
    --format='value[separator="\t"](name,size,generation,crc32c_hash,md5_hash)' \
    < /dev/null > "$tmp/raw.tsv"
  awk -F'\t' -v strip="estates/$path/" 'BEGIN { OFS = "\t" }
    function refuse(msg) { print msg ": " $0 > "/dev/stderr"; exit 1 }
    {
      if (index($1, strip) != 1) refuse("name outside " strip)
      name = substr($1, length(strip) + 1)
      if ($2 !~ /^[0-9]+$/) refuse("size is not digits")
      if ($3 !~ /^[0-9]+$/) refuse("generation is not digits")
      if ($4 == "") refuse("CRC32C is empty")
      print name, $2, $3, $4, $5
    }' "$tmp/raw.tsv" > "$tmp/out/objects/$key.tsv"
  if [[ ! -s "$tmp/out/objects/$key.tsv" ]]; then
    echo "no objects listed under $BUCKET/estates/$path/" >&2
    exit 1
  fi
  # Exactly one object ending in manifest.json, at the top of the export, with the MD5 of
  # the committed manifest.
  manifests="$(awk -F'\t' '$1 ~ /manifest\.json$/ { n++; if ($1 == "manifest.json") top = $5 }
    END { printf "%d\t%s", n, top }' "$tmp/out/objects/$key.tsv")"
  if [[ "${manifests%%$'\t'*}" != 1 || -z "${manifests#*$'\t'}" ]]; then
    echo "$path: expected exactly one manifest.json, at the top of the export" >&2
    exit 1
  fi
  listed_md5="$(printf '%s' "${manifests#*$'\t'}" | base64 -d | od -An -tx1 | tr -d ' \n')"
  committed_md5="$(md5sum "$here/$recorded" | cut -d' ' -f1)"
  if [[ "$listed_md5" != "$committed_md5" ]]; then
    echo "$path: manifest.json MD5 does not match $recorded" >&2
    exit 1
  fi
  listed=$(( listed + 1 ))
  total=$(( total + $(wc -l < "$tmp/out/objects/$key.tsv") ))
done < "$here/SHA256SUMS"

if [[ "$listed" -eq 0 || "$listed" -ne "$expected" ]]; then
  echo "listed $listed exports; SHA256SUMS records $expected" >&2
  exit 1
fi

{
  printf 'export\tobjects\tbytes\tlisting_sha256\n'
  for f in "$tmp/out/objects/"*.tsv; do
    sort -o "$f" "$f"
    key="$(basename "$f" .tsv)"
    count="$(wc -l < "$f" | tr -d ' ')"
    bytes="$(awk -F'\t' '{ s += $2 } END { printf "%d", s }' "$f")"
    digest="$(sha256sum "$f" | cut -d' ' -f1)"
    printf '%s\t%s\t%s\t%s\n' "$key" "$count" "$bytes" "$digest"
  done
} > "$tmp/out/OBJECTS.tsv"

if [[ "$mode" == write ]]; then
  mkdir -p "$dir"
  cp -R "$tmp/out/objects" "$dir/objects"
  cp "$tmp/out/OBJECTS.tsv" "$dir/OBJECTS.tsv"
  cat "$dir/OBJECTS.tsv"
  echo "total objects: $total"
  echo "OBJECTS.tsv sha256: $(sha256sum "$dir/OBJECTS.tsv" | cut -d' ' -f1)"
else
  if diff -u "$dir/OBJECTS.tsv" "$tmp/out/OBJECTS.tsv" && diff -r "$dir/objects" "$tmp/out/objects"; then
    echo "verified: $total objects in $listed recorded exports match $dir"
  else
    echo "CHANGED: the bucket no longer matches $dir" >&2
    exit 1
  fi
fi
