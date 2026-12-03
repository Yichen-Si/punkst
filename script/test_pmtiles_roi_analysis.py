#!/usr/bin/env python3
"""Exercise ROI counts, co-occurrence and probability summaries across point formats."""

from itertools import groupby
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from test_pmtiles_mixed_types import archive, archive_tiles, layer, read_tsv


def roi(name, left, right):
    ring = [[left, -1], [right, -1], [right, 1], [left, 1], [left, -1]]
    return {"type": "Feature", "properties": {"title": name},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


def indexed_fixture(prefix, records, widths, binary, *, xy=None, genes=None, counts=None, tile_size=500,
                    resolution=None):
    """Write equivalent tiled TSV or legacy binary observations."""
    k = sum(widths)
    top_k = sum(width << (4 * model) for model, width in enumerate(widths))
    xy = xy or [(x, 1) for x in range(1, len(records) + 1)]
    row_data = []
    dictionary = sorted(set(genes)) if genes and binary else []
    if binary:
        header = b""
        coordinate_type = "i" if resolution is not None else "f"
        layout = f"<2{coordinate_type}{'I' if dictionary else ''}{k}i{k}f"
        record_size = struct.calcsize(layout)
        for i, ((x, y), (ks, ps)) in enumerate(zip(xy, records)):
            feature = [dictionary.index(genes[i])] if dictionary else []
            row_data.append(struct.pack(layout, x, y, *feature, *ks, *ps))
        path = prefix.with_suffix(".bin")
    else:
        columns = ["#x", "y"]
        if genes:
            columns.append("gene")
        if counts:
            columns.append("ct")
        for model, width in enumerate(widths):
            for rank in range(1, width + 1):
                columns.extend([f"m{model}_K{rank}", f"m{model}_P{rank}"])
        header = ("\t".join(columns) + "\n").encode()
        record_size = 0
        for i, ((x, y), (ks, ps)) in enumerate(zip(xy, records)):
            fields = [x, y]
            if genes:
                fields.append(genes[i])
            if counts:
                fields.append(counts[i])
            for factor, probability in zip(ks, ps):
                fields.extend([factor, probability])
            row_data.append(("\t".join(map(str, fields)) + "\n").encode())
        path = prefix.with_suffix(".tsv")
    path.write_bytes(header + b"".join(row_data))
    native = xy if resolution is None else [(x * resolution, y * resolution) for x, y in xy]
    x, y = zip(*native)
    mode = int(binary) | (0x40 if dictionary else 0) | (6 if resolution is not None else 0)
    index = b"XITSKNUP" + struct.pack("<IiffIIII4f", mode, tile_size, resolution or 1, -1, top_k, record_size,
                                      len(dictionary), 2 if dictionary else 0, min(x), max(x), min(y), max(y))
    index += b"".join(name.encode().ljust(2, b"\0") for name in dictionary)
    pos = len(header)
    for (row, col), group in groupby(zip(native, row_data),
                                    lambda record: (math.floor(record[0][1] / tile_size),
                                                    math.floor(record[0][0] / tile_size))):
        batch = list(group)
        xs, ys = zip(*(coords for coords, _ in batch))
        end = pos + sum(len(data) for _, data in batch)
        index += struct.pack("<QQIiiiiii4x", pos, end, len(batch), math.floor(min(xs)), math.floor(max(xs)) + 1,
                             math.floor(min(ys)), math.floor(max(ys)) + 1, row, col)
        pos = end
    prefix.with_suffix(".index").write_bytes(index)
    return path


def check_tile_edges(binary, root):
    def points(rows):
        return layer("molecules", [(None, False, [[xy]], {"gene": gene}) for xy, gene in rows])

    tiles = [
        (1, points([((4096, 4096), "corner")])),
        (2, points([((4096, 16), "east"), ((4096, 16), "east"), ((4097, 16), "outside")])),
        (3, points([((16, 16), "interior")])),
        (4, points([((16, 4096), "south")])),
    ]
    buffered = tiles.copy()
    buffered[1] = (2, points([((4096, 16), "east")]))
    buffered[2] = (3, points([((16, 16), "interior"), ((0, 16), "east")]))
    source = root / "edge.pmtiles"
    geo = root / "seam.geojson"
    out = root / "seam"

    def check(raw, expected, bounds=(-1, -1, 1, 1)):
        source.write_bytes(raw)
        x0, y0, x1, y1 = bounds
        ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
        geo.write_text(json.dumps({"type": "Polygon", "coordinates": [ring]}))
        result = subprocess.run([binary, "tiles2rois", "--pmtiles", str(source),
                                 "--geojson", str(geo), "--out", str(out), "--threads", "1"],
                                text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        actual = int(out.with_suffix(".tsv").read_text().split("\t")[4])
        assert actual == expected, (bounds, actual, expected)

    tippecanoe = {"generator": "tippecanoe v2.55.0"}
    for args in ("--no-duplication --no-clipping --buffer 0", "-pcD",
                 "-p D", "'--prevent=cD'", "--prevent D",
                 "-n 'a name with a \"quote\"' --no-duplication"):
        single = archive_tiles(1, tiles, **tippecanoe, generator_options=f"tippecanoe {args}")
        check(single, 5)
        check(single, 5, (0, -1, 1, 0))
    for args in ("--buffer 5", "--buffer 0 --no-clipping", "--name --no-duplication",
                 "--name '-pD title'", "-- --no-duplication", "-nD", "-n -pD", "'--no-duplication"):
        check(archive_tiles(1, buffered, **tippecanoe, generator_options=f"tippecanoe {args}"), 2)
    check(archive_tiles(1, buffered, **tippecanoe), 2)
    check(archive_tiles(1, buffered), 2)
    check(archive_tiles(1, tiles, generator="pmpoint build-point-pmtiles"), 5)

    root_zoom = archive_tiles(0, [(0, points([((4096, 2048), "edge"), ((4095, 2048), "interior")]))],
                              **tippecanoe, generator_options="tippecanoe --no-duplication")
    check(root_zoom, 1, (199, -1, 201, 1))


def main(binary, root):
    check_tile_edges(binary, root)
    source = root / "molecules.pmtiles"
    points = [
        (2028, "A", 2, 0, 0, 0.75),
        (2040, "B", 3, "1", 1, 0.5),
        (2056, "A", 4, "NA", 1, 0.5),
        (2070, "B", 5, 0, "NA", 0.25),
    ]
    source.write_bytes(archive(layer("molecules", [
        (i + 1, False, [[(x, 2048)]],
         {"gene": gene, "count": count, "a_K1": a, "a_P1": p1, "a_K2": 1, "a_P2": 0.125,
          "b_K1": b, "b_P1": 1})
        for i, (x, gene, count, a, b, p1) in enumerate(points)
    ])))
    geo = root / "regions.geojson"
    geo.write_text(json.dumps({"type": "FeatureCollection",
                               "features": [roi("left", -3, 1), roi("right", -1, 3)]}))

    def run_on(command, name, args, inputs):
        path = root / name
        result = subprocess.run([binary, command, *map(str, inputs), "--out", str(path),
                                 *map(str, args)], text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        return path

    def run(command, name, *args):
        return run_on(command, name, args, ["--pmtiles", source])

    common = ["--geojson", geo, "--pmtiles-factor-prefix", "a", "--K", 2, "--roi-top-rank"]
    a = run("tiles2rois", "serial", *common, "--threads", 1)
    b = run("tiles2rois", "parallel", *common, "--threads", 4)
    for suffix in (".tsv", ".json", ".count_hist.tsv", ".factor_counts.tsv", ".gene_factor_counts.tsv"):
        assert a.with_suffix(suffix).read_bytes() == b.with_suffix(suffix).read_bytes(), suffix
    factors = read_tsv(b.with_suffix(".factor_counts.tsv"))
    assert [int(r["total_count"]) for r in factors if r["factor_id"] == "."] == [9, 12]
    pooled = run("tiles2rois", "pooled", *common, "--roi-pool-id", "union", "--threads", 4)
    rows = {r["factor_id"]: r for r in read_tsv(pooled.with_suffix(".factor_counts.tsv"))}
    assert rows["."]["total_count"] == "14" and rows["."]["total_records"] == "4"
    assert rows["."]["unassigned_count"] == "4" and rows["."]["hard_records"] == "1"
    assert rows["0"]["hard_count"] == "7" and rows["0"]["hard_records"] == "2"
    assert float(rows["0"]["p1_mass"]) == 2 * 0.75 + 5 * 0.25
    assert float(rows["1"]["p1_mass"]) == 3 * 0.5
    assert float(rows["1"]["soft_mass"]) == 3 * 0.5 + 14 * 0.125
    top = run("tiles2rois", "top", *common, "--roi-pool-id", "union", "--roi-max-rank", 1)
    for row in read_tsv(top.with_suffix(".factor_counts.tsv")):
        assert row["p1_mass"] == row["soft_mass"]

    paired = run("tile-op", "paired", "--prob-dot", "--prob-dot-paired",
                 "--pmtiles-factor-prefix", "a", "b", "--K", 2, 2, "--k2keep", 1, 1, "--threads", 4)
    assert read_tsv(paired.with_suffix(".coverage.tsv")) == [{"total_count": "14", "both_count": "5"}]
    cross = read_tsv(paired.with_suffix(".0v1.cross.tsv"))
    assert {(int(r["#K1"]), int(r["K2"])): float(r["Joint"]) for r in cross} == {(0, 0): 1.5, (1, 1): 1.5}

    def check_paired(input_args, total, both, counts):
        for threads in (1, 4):
            opts = ["--prob-dot", "--prob-dot-paired", "--threads", threads]
            all_ranks = run_on("tile-op", "all-ranks", opts, input_args)
            first_rank = run_on("tile-op", "first-rank", [*opts, "--k2keep", 1, 1], input_args)
            expected_all = {(0, 0): counts[0] * 0.75, (1, 0): counts[0] * 0.125,
                            (1, 1): counts[1] * 0.625}
            expected_first = {(0, 0): counts[0] * 0.75, (1, 1): counts[1] * 0.5}
            for prefix, table in [(all_ranks, expected_all), (first_rank, expected_first)]:
                assert read_tsv(prefix.with_suffix(".coverage.tsv")) == [
                    {"total_count": str(total), "both_count": str(both)}]
                rows = read_tsv(prefix.with_suffix(".0v1.cross.tsv"))
                assert {(int(r["#K1"]), int(r["K2"])): float(r["Joint"]) for r in rows} == table, rows
                marginal = read_tsv(prefix.with_suffix(".0.marginal.tsv"))
                expected_marginal = {0: table[(0, 0)], 1: table.get((1, 0), 0) + table[(1, 1)]}
                assert {int(r["#K"]): float(r["Sum"]) for r in marginal} == expected_marginal

    pm_inputs = ["--pmtiles", source, "--pmtiles-factor-prefix", "a", "b", "--K", 2, 2]
    check_paired(pm_inputs, 14, 5, [2, 3])
    weighted = run_on("export-pmtiles", "weighted", ["--binary", "--pmtiles-factor-prefix", "a", "b",
                                                     "--K", 2, 2], ["--in", source])
    check_paired(["--in", weighted, "--binary"], 14, 5, [2, 3])
    records = [
        ([0, 1, 0], [0.75, 0.125, 1]),
        ([1, 1, 1], [0.5, 0.125, 1]),
        ([-1, 1, 1], [0, 0.125, 1]),
        ([0, 1, -1], [0.25, 0.125, 0]),
    ]
    for binary_mode in (False, True):
        flags = ["--binary"] if binary_mode else []
        merged = root / "merged"
        indexed_fixture(merged, records, [2, 1], binary_mode)
        check_paired(["--in", merged, *flags], 4, 2, [1, 1])
        a_file, b_file = root / "model-a", root / "model-b"
        indexed_fixture(a_file, [(k[:2], p[:2]) for k, p in records] + [([1, 0], [1, 0])], [2], binary_mode)
        second = indexed_fixture(b_file, [(k[2:], p[2:]) for k, p in records], [1], binary_mode)
        check_paired(["--in", a_file, *flags, "--merge-emb", second], 4, 2, [1, 1])

    counts_path = root / "counted-tsv"
    indexed_fixture(counts_path, records, [2, 1], False, counts=[2, 3, 4, 5])
    check_paired(["--in", counts_path, "--icol-count", 2], 14, 5, [2, 3])
    indexed_fixture(a_file, [(k[:2], p[:2]) for k, p in records] + [([1, 0], [1, 0])],
                    [2], False, counts=[2, 3, 4, 5, 100])
    second = indexed_fixture(b_file, [(k[2:], p[2:]) for k, p in records], [1], False)
    check_paired(["--in", a_file, "--icol-count", 2, "--merge-emb", second], 14, 5, [2, 3])

    no_pairs = root / "unpaired"
    indexed_fixture(no_pairs, records[2:], [2, 1], False)
    empty = run_on("tile-op", "empty", ["--prob-dot", "--prob-dot-paired", "--threads", 4],
                   ["--in", no_pairs])
    assert read_tsv(empty.with_suffix(".coverage.tsv")) == [{"total_count": "2", "both_count": "0"}]
    assert not read_tsv(empty.with_suffix(".0v1.cross.tsv"))

    window = run("cooccurrence", "windows", "--radii", 0.5, 1.6, "--window-size", 10,
                 "--weight-by-count", "--threads", 4)
    pairs = read_tsv(window.with_suffix(".window_pairs.tsv"))
    assert {(int(r["window_x"]), r["label_a"], r["label_b"]): float(r["count"])
            for r in pairs if float(r["radius_min"]) > 0} == {
        (-1, "A", "B"): 6, (-1, "B", "A"): 6, (0, "A", "B"): 20, (0, "B", "A"): 20}
    dictionary = root / "genes.txt"
    dictionary.write_text("A\nB\n")
    for side, bounds in [(-1, (-10, 0, 0, 10)), (0, (0, 0, 10, 10))]:
        for radius in (0.5, 1.6):
            one = run("cooccurrence", "single", "--radius", radius, "--bounding-boxes", *bounds,
                      "--feature-dict", dictionary, "--weight-by-count", "--sparsity-threshold", 1,
                      "--threads", 4)
            expected = {}
            for line in one.with_suffix(".mtx.tsv").read_text().splitlines():
                i, j, count = map(int, line.split())
                expected[("AB"[i], "AB"[j])] = count
            cumulative = {}
            for row in pairs:
                if int(row["window_x"]) == side and float(row["radius_max"]) <= radius:
                    key = (row["label_a"], row["label_b"])
                    cumulative[key] = cumulative.get(key, 0) + float(row["count"])
            assert cumulative == expected, (side, radius, cumulative, expected)
    hard = run("cooccurrence", "factor-windows", "--radii", 0.5, 1.6, "--window-size", 10,
               "--pmtiles-factor-prefix", "a", "--K", 2, "--threads", 4)
    marginals = read_tsv(hard.with_suffix(".window_marginals.tsv"))
    assert {(int(r["window_x"]), r["label"]): int(r["n_records"]) for r in marginals} == {
        (-1, "0"): 1, (-1, "1"): 1, (0, "0"): 1}

    xy = [((x - 2048) * 2 * 20037508.3428 / 4096 / 100000, 0) for x, *_ in points]
    genes = [p[1] for p in points]
    same_tsv = indexed_fixture(root / "same", records, [2, 1], False, xy=xy,
                               genes=genes, counts=[p[2] for p in points])
    same_tsv_args = ["--in-tsv", same_tsv, "--in-index", same_tsv.with_suffix(".index")]
    weighted_args = ["--in-bin", weighted.with_suffix(".bin"), "--in-index", weighted.with_suffix(".index")]
    hole = roi("hole", -0.9, -0.6)["geometry"]["coordinates"][0]
    for point in hole:
        point[1] /= 2
    whole = roi("with_hole", -3, 3)
    whole["geometry"]["coordinates"].append(hole)
    cropped = root / "hole.geojson"
    cropped.write_text(json.dumps(whole))
    prob_inputs = [pm_inputs, ["--in", weighted, "--binary"], ["--in", root / "same", "--icol-count", 3]]
    aliases = ["--geojson", "--extract-region-geojson", "--pmtiles-roi"]
    cover = ".coverage.tsv"
    cross = ".0v1.cross.tsv"
    for args, alias in zip(prob_inputs, aliases):
        for threads in (1, 4):
            prob = ["--prob-dot", "--prob-dot-paired", "--threads", threads]
            selected = run_on("tile-op", "prob-cropped", [*prob, alias, cropped], args)
            assert read_tsv(selected.with_suffix(cover)) == [{"total_count": "11", "both_count": "2"}]
            assert {(int(row["#K1"]), int(row["K2"])): float(row["Joint"])
                    for row in read_tsv(selected.with_suffix(cross))} == {(0, 0): 1.5, (1, 0): 0.25}
            intersected = run_on("tile-op", "prob-intersected", [
                *prob, alias, cropped, "--xmin", -3, "--xmax", 1, "--ymin", -0.5, "--ymax", 0.5], args)
            assert read_tsv(intersected.with_suffix(cover)) == [{"total_count": "6", "both_count": "2"}]
            disjoint = run_on("tile-op", "prob-disjoint", [
                *prob, alias, cropped, "--xmin", 10, "--xmax", 20, "--ymin", -1, "--ymax", 1], args)
            assert read_tsv(disjoint.with_suffix(cover)) == [{"total_count": "0", "both_count": "0"}]
            for suffix in (cross, ".0.joint.tsv", ".1.marginal.tsv"):
                assert not read_tsv(disjoint.with_suffix(suffix))

    for flag, message in [
        (["--pmtiles-count-field", "typo"], "lacks the count property 'typo'"),
        (["--pmtiles-count-field", "count", "--pmtiles-unit-count"], "mutually exclusive"),
        (["--geojson", cropped, "--pmtiles-roi", cropped], "Supply one polygon ROI"),
        (["--extract-region"], "cannot be combined with another operation"),
    ]:
        result = subprocess.run([binary, "tile-op", *map(str, pm_inputs), "--out", str(root / "rejected"),
                                 "--prob-dot", *map(str, flag)], capture_output=True, text=True)
        assert result.returncode and message in result.stderr, result.stderr

    explicitly_counted = run_on("tile-op", "explicit-count", [
        "--prob-dot", "--prob-dot-paired", "--pmtiles-count-field", "count", "--threads", 4], pm_inputs)
    assert read_tsv(explicitly_counted.with_suffix(cover)) == [{"total_count": "14", "both_count": "5"}]
    no_count = root / "no-count.pmtiles"
    no_count.write_bytes(archive(layer("no_count", [(1, False, [[(2048, 2048)]],
        {"gene": "A", "a_K1": 0, "a_P1": 1, "b_K1": 0, "b_P1": 1})])))
    implicit_unit = run_on("tile-op", "default-count", ["--prob-dot", "--prob-dot-paired"], [
        "--pmtiles", no_count, "--pmtiles-factor-prefix", "a", "b", "--K", 1, 1])
    assert read_tsv(implicit_unit.with_suffix(cover)) == [{"total_count": "1", "both_count": "1"}]

    roi_args = ["--geojson", cropped, "--roi-pool-id", "union", "--roi-top-rank",
                "--roi-max-rank", 1, "--K", 2, "--threads", 4]
    same_roi = [run_on("tiles2rois", f"same-roi-{i}", [*roi_args, "--factor-model", model], args)
                for i, (args, model) in enumerate(zip(
                    [["--pmtiles", source], weighted_args, same_tsv_args], ["a", "a", "m0"]))]
    for suffix in (".tsv", ".count_hist.tsv"):
        assert len({p.with_suffix(suffix).read_bytes() for p in same_roi}) == 1, suffix
    for suffix in (".factor_counts.tsv", ".gene_factor_counts.tsv"):
        normalized = []
        for p in same_roi:
            rows = read_tsv(p.with_suffix(suffix))
            for row in rows:
                row.pop("model")
            normalized.append(rows)
        assert normalized[0] == normalized[1] == normalized[2], suffix
    assert same_roi[0].with_suffix(".tsv").read_text().split("\t")[4] == "11"
    no_data = root / "disjoint.geojson"
    no_data.write_text(json.dumps(roi("far", 20, 30)))
    for point_args in (["--pmtiles", source], weighted_args, same_tsv_args):
        empty_filter = run_on("tiles2rois", "empty-filter", [
            "--geojson", cropped, "--pmtiles-roi", no_data, "--min-count", 0, "--threads", 4], point_args)
        assert empty_filter.with_suffix(".tsv").read_text().split("\t")[3:] == ["0", "0\n"]
    filtered = run_on("tiles2rois", "filtered", [*roi_args, "--factor-model", "m0", "--min-count", 12], same_tsv_args)
    assert not filtered.with_suffix(".tsv").read_text()
    for suffix in (".factor_counts.tsv", ".gene_factor_counts.tsv", ".count_hist.tsv"):
        assert not read_tsv(filtered.with_suffix(suffix)), suffix

    domain = root / "regions.pmtiles"
    domain.write_bytes(archive(layer("regions", [
        (1, True, [[(2010, 2038), (2080, 2038), (2080, 2058), (2010, 2058)]], {"rid": "domain"}),
    ])))
    domain_opts = ["--pmtiles-domain", domain, "--pmtiles-domain-id-field", "rid", "--threads", 4]
    native = run_on("tiles2rois", "pm-domain-tsv", domain_opts, same_tsv_args)
    archived = run_on("tiles2rois", "pm-domain-pmtiles", domain_opts, ["--pmtiles", source])
    assert native.with_suffix(".tsv").read_bytes() == archived.with_suffix(".tsv").read_bytes()
    assert native.with_suffix(".tsv").read_text().split("\t")[4] == "14"

    large_count = 2**53 + 1
    large = indexed_fixture(root / "large", records[:1], [2, 1], False,
                            xy=xy[:1], genes=genes[:1], counts=[large_count])
    preserved = run_on("tiles2rois", "large-count", domain_opts, [
        "--in-tsv", large, "--in-index", large.with_suffix(".index")])
    assert preserved.with_suffix(".tsv").read_text().split("\t")[4] == str(large_count)

    for case, inputs in enumerate([same_tsv_args, weighted_args]):
        same = run_on("cooccurrence", f"same-window-{case}", [
            "--radii", 0.5, 1.6, "--window-size", 10, "--weight-by-count", "--threads", 4], inputs)
        for suffix in (".window_pairs.tsv", ".window_marginals.tsv"):
            rows = lambda prefix: sorted(sorted(row.items()) for row in read_tsv(prefix.with_suffix(suffix)))
            assert rows(same) == rows(window), suffix

    # The pair at distance exactly one spans storage blocks. The window origin
    # puts it in the same analysis window while separating the third record.
    exact_records = [([0], [1]), ([1], [1]), ([0], [1])]
    for indexed_binary in (False, True):
        exact = indexed_fixture(root / "exact", exact_records, [1], indexed_binary,
                                xy=[(1, 0), (2, 0), (3, 0)], genes=["A", "B", "A"],
                                counts=[300, 900, 800], tile_size=2)
        args = ["--in-bin" if indexed_binary else "--in-tsv", exact, "--in-index", exact.with_suffix(".index")]
        ringed = run_on("cooccurrence", "exact-windows", [
            "--radii", 1, 2, "--window-size", 2, "--window-origin", 1, 0,
            "--weight-by-count", "--factor-model", "0" if indexed_binary else "m0", "--K", 2, "--threads", 4], args)
        expected = 1 if indexed_binary else 270000
        rows = read_tsv(ringed.with_suffix(".window_pairs.tsv"))
        assert {(r["window_x"], r["radius_max"], r["count"]) for r in rows if r["label_a"] != r["label_b"]} == {
            ("0", "1", str(expected))}
        assert json.loads(ringed.with_suffix(".windows.json").read_text())["window_origin"] == [1, 0]
        native = run_on("cooccurrence", "native-windows", ["--radii", 1, 2, "--threads", 4], args)
        native_rows = read_tsv(native.with_suffix(".window_pairs.tsv"))
        assert {(r["window_x"], r["radius_max"]) for r in native_rows if r["label_a"] != r["label_b"]} == {
            ("1", "1")}
        assert json.loads(native.with_suffix(".windows.json").read_text())["window_size"] == 2

    # The scale is encoded in the file header, while index bounds are already in tissue units.
    native_xy = [(1, 0), (2, 0), (3, 0)]
    scaled_xy = [(2, 0), (4, 0), (6, 0)]
    both_models = [([0, 0], [1, 1]), ([1, 1], [1, 1]), ([0, 1], [1, 1])]
    boundary = root / "boundary.geojson"
    boundary_shape = roi("boundary", 1, 3)
    boundary_shape["geometry"]["coordinates"].append([
        [2, -0.5], [2.5, -0.5], [2.5, 0.5], [2, 0.5], [2, -0.5]])
    boundary.write_text(json.dumps(boundary_shape))
    expected = None
    for xy, resolution, indexed_binary in [(native_xy, None, False), (scaled_xy, 0.5, False),
                                            (scaled_xy, 0.5, True)]:
        prefix = root / "rescaled"
        data = indexed_fixture(prefix, both_models, [1, 1], indexed_binary,
                               xy=xy, genes=["A", "B", "A"], tile_size=2, resolution=resolution)
        args = ["--in-bin" if indexed_binary else "--in-tsv", data, "--in-index", data.with_suffix(".index")]
        region_counts = run_on("tiles2rois", "rescaled-roi",
                               ["--geojson", boundary, "--min-count", 0, "--threads", 4], args)
        ringed = run_on("cooccurrence", "rescaled-windows", [
            "--radii", 1, 2, "--window-size", 2, "--window-origin", 1, 0, "--threads", 4], args)
        values = [region_counts.with_suffix(".tsv").read_text(), ringed.with_suffix(".window_pairs.tsv").read_text(),
                  ringed.with_suffix(".window_marginals.tsv").read_text()]
        if expected is None:
            expected = values
            assert values[0].split("\t")[4] == "3"  # exterior and hole edges are included
            assert {(r["window_x"], r["radius_max"]) for r in read_tsv(ringed.with_suffix(".window_pairs.tsv"))
                    if r["label_a"] != r["label_b"]} == {("0", "1")}
        else:
            assert values == expected
        tile_input = ["--in", prefix, *(["--binary"] if indexed_binary else [])]
        for threads in (1, 4):
            prob = ["--prob-dot", "--prob-dot-paired", "--threads", threads]
            edge = run_on("tile-op", "edge", [
                *prob, "--geojson", boundary, "--xmin", 1, "--xmax", 2, "--ymin", 0, "--ymax", 1], tile_input)
            assert read_tsv(edge.with_suffix(cover)) == [{"total_count": "1", "both_count": "1"}]
            assert [(r["#K1"], r["K2"]) for r in read_tsv(edge.with_suffix(cross))] == [("0", "0")]
            thin = run_on("tile-op", "thin", [
                *prob, "--xmin", 1.00000012, "--xmax", 1.00000060, "--ymin", -1, "--ymax", 1], tile_input)
            assert read_tsv(thin.with_suffix(cover)) == [{"total_count": "0", "both_count": "0"}]

    for binary_mode in (False, True):
        for threads in (1, 4):
            main, other = root / "join-a", root / "join-b"
            annotations = [([0], [1]), ([1], [1])]
            attrs = dict(xy=[(2, 0), (4, 0)], resolution=0.5, genes=["A", "B"] if binary_mode else None)
            indexed_fixture(main, annotations, [1], binary_mode, **attrs)
            secondary = indexed_fixture(other, annotations, [1], binary_mode, **attrs)
            args = ["--in", main, *(["--binary"] if binary_mode else []), "--merge-emb", secondary]
            joined = run_on("tile-op", "joined-crop", [
                "--prob-dot", "--prob-dot-paired", "--threads", threads,
                "--xmin", 0.5, "--xmax", 1.5, "--ymin", -1, "--ymax", 1], args)
            assert read_tsv(joined.with_suffix(cover)) == [{"total_count": "1", "both_count": "1"}]
            assert [(r["#K1"], r["K2"]) for r in read_tsv(joined.with_suffix(cross))] == [("0", "0")]

    precise = root / "precise"
    indexed_fixture(precise, both_models[:2], [1, 1], False,
                    xy=[(1000.0000002, 0), (1000.0000007, 0)])
    tiny = run_on("tile-op", "tiny", [
        "--prob-dot", "--prob-dot-paired", "--threads", 4,
        "--xmin", 1000.0000001, "--xmax", 1000.0000005, "--ymin", -1, "--ymax", 1], ["--in", precise])
    assert read_tsv(tiny.with_suffix(cover)) == [{"total_count": "1", "both_count": "1"}]
    assert [(r["#K1"], r["K2"]) for r in read_tsv(tiny.with_suffix(cross))] == [("0", "0")]
    print("Cross-format ROI counts, paired probabilities and inclusive co-occurrence passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(str(Path(sys.argv[1]).resolve()), Path(tmp))
