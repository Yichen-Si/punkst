#!/usr/bin/env bash
set -euo pipefail

tag="$1"
assets_dir="$(cd "$2" && pwd)"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT

verify() {
  local downloaded="$scratch/downloaded"
  mkdir "$downloaded"
  gh release download "$tag" --pattern '*' --dir "$downloaded"
  diff -qr "$assets_dir" "$downloaded"
  (cd "$downloaded" && sha256sum --strict -c SHA256SUMS)
}

(cd "$assets_dir" && sha256sum --strict -c SHA256SUMS)
if status="$(gh release view "$tag" --json isDraft --jq .isDraft)"; then
  if [[ "$status" == false ]]; then
    verify
    exit
  fi
else
  flags=()
  if [[ "$tag" == *-* ]]; then flags+=(--prerelease); fi
  gh release create "$tag" --verify-tag --draft --title "punkst $tag" \
    --notes 'Linux x86-64 and macOS binaries. See the installation guide for CPU and OS requirements. Verify the downloads with SHA256SUMS.' \
    "${flags[@]}"
fi

gh release upload "$tag" "$assets_dir"/* --clobber
verify
gh release edit "$tag" --draft=false
