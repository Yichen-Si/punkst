"""Check the exact release matrix and produce its manifest and SHA256SUMS."""

import hashlib
import json
from pathlib import Path
import shutil
import sys


def assemble(version, packages, results, output):
    linux = {
        f"punkst-{version}-linux-{tier}-glibc{glibc}.tar.gz": (tier, glibc)
        for tier in ("x86_64", "x86_64-v3", "x86_64-v4")
        for glibc in ("2.17", "2.28")
    }
    expected = set(linux) | {
        f"punkst-{version}-macos-{arch}.tar.gz" for arch in ("arm64", "x86_64")
    }
    actual = {file.name for file in packages.glob("*.tar.gz")}
    if actual != expected:
        raise ValueError(f"missing assets {sorted(expected - actual)}; unexpected {sorted(actual - expected)}")
    sums = []
    manifest = []
    for name in sorted(expected):
        with (packages / name).open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        sums.append(f"{digest}  {name}\n")
        if name in linux:
            markers = results.rglob(f"{name}.passed")
            if not any(marker.read_text().strip() == digest for marker in markers):
                raise ValueError(f"no runtime smoke test passed for {name} with digest {digest}")
            row = json.loads((packages / f"{version}-linux-manifest.{name[:-7]}.jsonl").read_text())
            tier, glibc = linux[name]
            if row != dict(version=version, tier=tier, glibc_min=glibc, asset=name,
                           sha256_file="SHA256SUMS"):
                raise ValueError(f"invalid manifest row for {name}")
            manifest.append(json.dumps(row) + "\n")
    output.mkdir()
    for name in sorted(expected):
        shutil.copyfile(packages / name, output / name)
    (output / "SHA256SUMS").write_text("".join(sums))
    (output / f"{version}-linux-manifest.jsonl").write_text("".join(manifest))


if __name__ == "__main__":
    assemble(sys.argv[1], *map(Path, sys.argv[2:]))
