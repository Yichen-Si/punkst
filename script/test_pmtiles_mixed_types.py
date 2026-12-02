#!/usr/bin/env python3
"""Regression test for mixed MVT properties. Pass the path to punkst."""

import csv
import gzip
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def varint(n):
    result = bytearray()
    while n >= 128:
        result.append((n & 127) | 128)
        n >>= 7
    result.append(n)
    return result


def varints(values):
    return b"".join(map(varint, values))


def zig(n):
    return 2 * n if n >= 0 else -2 * n - 1


def field(n, v):
    if isinstance(v, int):
        return varint(n << 3) + varint(v)
    return varint(n << 3 | 2) + varint(len(v)) + v


def geometry(groups, polygon):
    previous_x = previous_y = 0
    result = []
    for group in groups:
        result += [9 if polygon else len(group) * 8 + 1]
        for i, (x, y) in enumerate(group):
            if polygon and i == 1:
                result += [(len(group) - 1) * 8 + 2]
            result += [zig(x - previous_x), zig(y - previous_y)]
            previous_x, previous_y = x, y
        if polygon:
            result += [15]
    return varints(result)


def layer(name, rows):
    keys, values, features = [], [], []
    for fid, polygon, groups, props in rows:
        tags = []
        for key, value in props.items():
            if key not in keys:
                keys.append(key)
            if isinstance(value, str):
                encoded = field(1, value.encode())
            elif isinstance(value, float):
                encoded = b"\x19" + struct.pack("<d", value)
            elif value >= 0:
                encoded = field(5, value)
            else:
                encoded = field(6, zig(value))
            if encoded not in values:
                values.append(encoded)
            tags.extend([keys.index(key), values.index(encoded)])
        features.append(
            (field(1, fid) if fid is not None else b"")
            + field(2, varints(tags)) + field(3, 3 if polygon else 1)
            + field(4, geometry(groups, polygon))
        )
    return field(3, field(15, 2) + field(1, name.encode())
                 + b"".join(field(2, f) for f in features)
                 + b"".join(field(3, k.encode()) for k in keys)
                 + b"".join(field(4, v) for v in values)
                 + field(5, 4096))


def archive(raw_tile):
    data = gzip.compress(raw_tile)
    # One z0 tile with ID 0, a run length of 1, and an encoded offset of 1.
    root = gzip.compress(varints([1, 0, 1, len(data), 1]))
    metadata = gzip.compress(b'{"coordinate_mode":"epsg3857","coord_scale":100000}')
    metadata_offset = 127 + len(root)
    data_offset = metadata_offset + len(metadata)
    header = b"PMTiles\x03" + struct.pack(
        "<11Q", 127, len(root), metadata_offset, len(metadata), data_offset, 0,
        data_offset, len(data), 1, 1, 1,
    )
    header += bytes([1, 2, 2, 1, 0, 0]) + bytes(25)
    return header + root + metadata + data


def export(binary, source, output, *options):
    result = subprocess.run(
        [binary, "export-pmtiles", "--in", str(source), "--out", str(output), *options],
        text=True, capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr)


def read_tsv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main(binary):
    numbers = [15, "NA", 23]
    decimals = [2, 0.125, "NaN"]
    mixed = [0.12345678901234567, "labeled", 9007199254740993]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for polygon in (False, True):
            rows = []
            for index in range(3):
                x = 2020 + 15 * index
                positions = [(x, 2020)]
                if polygon:
                    positions += [(x + 5, 2020), (x + 5, 2025), (x, 2025)]
                rows.append((index + 1, polygon, [positions], {
                    "row": index, "topK": numbers[index], "numeric": decimals[index],
                    "mixed": mixed[index],
                }))
            source = root / "fixture.pmtiles"
            source.write_bytes(archive(layer("fixture", rows)))
            legacy, generic = root / "legacy", root / "generic"
            export(binary, source, legacy, *(["--polygon"] if polygon else ["--tile-size", "500"]))
            actual = sorted(read_tsv(root / "legacy.tsv"), key=lambda row: int(row["row"]))
            assert [row["topK"] for row in actual] == ["15", "NA", "23"], actual
            assert [float(row["numeric"]) for row in actual[:2]] == decimals[:2], actual
            assert actual[2]["numeric"] == "NA", actual
            assert [row["mixed"] for row in actual] == [str(value) for value in mixed], actual

            export(binary, source, generic, "--generic")
            if polygon:
                actual = [json.loads(line)["properties"] for line in
                          (root / "generic.polygons.jsonl").read_text().splitlines()]
            else:
                actual = read_tsv(root / "generic.points.tsv")
            assert len(actual) == len(rows), actual
            for row in actual:
                expected = rows[int(row["row"])][-1]
                for key, value in expected.items():
                    if polygon:
                        assert type(row[key]) is type(value) and row[key] == value, row
                    else:
                        assert row[key] == str(value), row
    print("Mixed-type PMTiles export checks passed")


if __name__ == "__main__":
    main(str(Path(sys.argv[1]).resolve()))
