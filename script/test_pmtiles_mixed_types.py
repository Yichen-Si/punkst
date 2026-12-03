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
    return archive_tiles(0, [(0, raw_tile)])


def archive_tiles(zoom, tiles, **metadata_fields):
    payloads = [gzip.compress(tile) for _, tile in tiles]
    n = len(tiles)
    deltas = [tile_id - (tiles[i - 1][0] if i else 0) for i, (tile_id, _) in enumerate(tiles)]
    # One directory entry per tile. Zero offsets after the first payload indicate contiguous data.
    root = gzip.compress(varints([n, *deltas, *([1] * n), *map(len, payloads), 1, *([0] * (n - 1))]))
    data = b"".join(payloads)
    metadata = gzip.compress(json.dumps(
        {"coordinate_mode": "epsg3857", "coord_scale": 100000, **metadata_fields}).encode())
    metadata_offset = 127 + len(root)
    data_offset = metadata_offset + len(metadata)
    header = b"PMTiles\x03" + struct.pack(
        "<11Q", 127, len(root), metadata_offset, len(metadata), data_offset, 0,
        data_offset, len(data), n, n, n,
    )
    header += bytes([1, 2, 2, 1, zoom, zoom]) + bytes(25)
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


def precision_checks(binary, root, polygon):
    cell_ids = [3474661400209100711, -(2**63), 2**64 - 1, -(2**31) - 1, 2**31, 2**31 - 1]
    mixed = [16777217, 0.25, "NaN", -16777217, 0.12345678901234567, None]
    rows = []
    for row, (cell_id, number) in enumerate(zip(cell_ids, mixed)):
        x = 2020 + 15 * row
        vertices = [(x, 2020)]
        if polygon:
            vertices.extend([(x + 5, 2020), (x + 5, 2025), (x, 2025)])
        properties = {"row": row, "cell_id": cell_id}
        if number is not None:
            properties["number"] = number
        rows.append((row + 1, polygon, [vertices], properties))

    source = root / "wide.pmtiles"
    destination = root / "wide-export"
    geometry_options = ["--polygon"] if polygon else ["--tile-size", "500"]
    source.write_bytes(archive(layer("fixture", rows)))
    export(binary, source, destination, *geometry_options, "--prob-digits", "16")
    actual = sorted(read_tsv(destination.with_suffix(".tsv")), key=lambda record: int(record["row"]))
    assert [record["cell_id"] for record in actual] == list(map(str, cell_ids)), actual
    assert [actual[i]["number"] for i in (0, 3)] == ["16777217", "-16777217"], actual
    assert [float(actual[i]["number"]) for i in (1, 4)] == [mixed[1], mixed[4]], actual
    assert [actual[i]["number"] for i in (2, 5)] == ["NA", "NA"], actual

    source.write_bytes(archive_tiles(1, [
        (1, layer("fixture", [rows[1], rows[4]])),
        (2, layer("fixture", [rows[0], rows[2], rows[3]])),
    ]))
    export(binary, source, destination, *geometry_options, "--prob-digits", "16")
    actual = {int(record["row"]): record for record in read_tsv(destination.with_suffix(".tsv"))}
    assert set(actual) == {0, 1, 2, 3, 4}, actual
    assert all(actual[i]["cell_id"] == str(cell_ids[i]) for i in actual), actual
    assert actual[0]["number"] == "16777217" and actual[3]["number"] == "-16777217", actual
    assert float(actual[4]["number"]) == mixed[4] and actual[2]["number"] == "NA", actual


def z_precision_check(binary, root):
    source = root / "z.pmtiles"
    source.write_bytes(archive(layer("fixture", [
        (row, False, [[(2020 + row, 2020)]], {"row": row, "z": z})
        for row, z in enumerate([1.00000001, 1.00000002, 1.00000003])
    ])))
    output = root / "z-export"
    export(binary, source, output, "--tile-size", "500", "--coord-digits", "10",
           "--zmin", "1.00000002", "--zmax", "1.00000003")
    actual = read_tsv(output.with_suffix(".tsv"))
    assert [(record["row"], record["z"]) for record in actual] == [("1", "1.0000000200")], actual
    for values, lower, upper in [
        ([9007199254740993, 9007199254740995, 9007199254740996], 9007199254740994, 9007199254740996),
        ([-9007199254740999, -9007199254740997, -9007199254740996], -9007199254740998, -9007199254740996),
    ]:
        source.write_bytes(archive(layer("fixture", [
            (row, False, [[(2020 + row, 2020)]], {"row": row, "z": z})
            for row, z in enumerate(values)
        ])))
        export(binary, source, output, "--tile-size", "500", "--zmin", str(lower), "--zmax", str(upper))
        actual = read_tsv(output.with_suffix(".tsv"))
        assert [(record["row"], record["z"]) for record in actual] == [("1", str(values[1]))], actual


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
            precision_checks(binary, root, polygon)
        z_precision_check(binary, root)
    print("Mixed-type PMTiles export checks passed")


if __name__ == "__main__":
    main(str(Path(sys.argv[1]).resolve()))
