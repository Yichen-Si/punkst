# tile-op

**`tile-op` provides utilities to view and manipulate the tiled data files** created by `punkst pixel-decode` or `punkst pts2tiles`.

This module is under active development and any suggestions or requests will be most welcome.

For PMTiles archive export and pyramid building see [pmtiles](pmtiles.md).

Caution:

Some operations related to smoothing, spatial profiling, and factor masks treat the inference output as a raster multi-channel image where the channel intensities are the factor probabilities. This works well when `pixel-decode` is run with a moderate `--pixel-res`, like `0.5` or `1` for submicron resolution data, or `2` for Visium HD data. If the input was generated at a much finer grid, you can request a coarser raster grid for these operations with `--raster-pixel-res`.

## Available Operations

- Basic inspection, conversion, and region query
    - [Print Index](#print-index)
    - [Fix Fragmented Tiles](#fix-fragmented-tiles)
    - [Region Query](#region-query)
    - [Export as TSV](#convert-to-tsv)
    - [Export as PMTiles](#write-pmtiles)

- Joining, annotating, and aggregation
    - [Merge Multiple Inference Results](#merge-multiple-inference-results)
    - [Annotate Points with Inference Results](#annotate-points-with-inference-results)
    - [Aggregate Results by Cell](#aggregate-results-by-cell)

- Factor-distribution summaries
    - [Compute Joint Probability Distributions](#compute-joint-probability-distributions)
    - [Compute Confusion Matrix](#compute-confusion-matrix)

- Spatial profiling and factor masks
    - [Denoise Top Labels](#denoise-top-labels)
    - [Compute Basic Spatial Metrics](#compute-basic-spatial-metrics)
    - [Shell and Surface Profiles](#shell-and-surface-profiles)
    - [Profile the Area Covered by One Focal Factor](#profile-the-area-covered-by-one-focal-factor)
    - [Soft Factor Mask](#soft-factor-mask)
    - [Soft Mask Composition](#soft-mask-composition)
    - [Hard Factor Mask](#hard-factor-mask)

(Each operation is intended to be used independently, though some operations can be combined to a pipeline, e.g. denoise the factor predictions then profile surface distance; merging multiple inference files before annotating all onto one transcript file)

## Usage

### Main input & output
The main input are the tiled pixel level files created by `punkst pixel-decode` (either in the custom binary format or in plain TSV format) or `punkst pts2tiles`.

You can specify the pair of data and index files using `--in-data` and `--in-index`, or specify the prefix using `--in`.
When using `--in`, without `--binary`, the tool assumes the data file is `<in>.tsv` and the index file is `<in>.index`, and with `--binary` it assumes the data file is `<in>.bin` and the index file is `<in>.index`.

Use `--out` to specify the output prefix. In some operations use `--binary-out` to specify that the output is to be written in binary format.

### Feature-specific Inputs

`tile-op` recognizes feature-bearing inference outputs (`mode & 0x40`). These are currently produced by:

- `punkst pixel-decode --single-feature-pixel`
- `punkst pixel-decode --single-molecule`
- `punkst pts2tiles --tile-op-factor-tsv --binary-out` with `--icol-feature` and `--feature-dict`

In both cases, each binary record carries an additional feature index in addition to coordinates and factor probabilities, so `tile-op` uses feature-aware loaders / matching logic where supported.

Current `tile-op` support for these inputs is:

- supported:
    - `--dump-tsv`
    - `--extract-region`
    - `--extract-region-geojson`
    - `--reorganize`
    - `--merge-emb`
    - `--annotate-pts`
    - `--annotate-cell`
    - `--prob-dot`
    - `--confusion`
    - direct `--write-mlt-pmtiles` and `--write-mvt-pmtiles`
- raster image processing style operations are not supported:
    - `--smooth-top-labels`
    - `--spatial-metrics`
    - `--shell-surface`
    - `--profile-one-factor-mask`
    - `--soft-factor-mask`
    - `--soft-mask-composition`
    - `--hard-factor-mask`

Additional flags used with supported single-molecule workflows:

- `--icol-feature`: 0-based feature-name column in the query TSV for `--annotate-pts` and `--annotate-cell`

Feature-bearing binary indexes now embed their feature dictionary directly in the `.index` file:

- `tile-op` no longer takes `--features`
- `--dump-tsv`, `--merge-emb`, `--annotate-pts`, `--annotate-cell`, and feature-aware `--prob-dot` decode names from the embedded dictionary
- direct `--write-mlt-pmtiles` and `--write-mvt-pmtiles` also use the embedded dictionary
- when multiple feature-bearing sources are merged together, `tile-op` first compares dictionaries and then either uses the original indices directly or remaps them through a canonical union of feature names

### Weighted molecule binary input

[Binary export from PMTiles](pmtiles.md#export-molecule-annotations-to-indexed-binary)
can store several factor models and a positive integer count per record.
Use `--in PREFIX --binary` with `--prob-dot`, `--confusion`,
`--extract-region`, `--extract-region-geojson`, or `--dump-tsv`.
The TSV inspection output includes a `count` column. Both `--prob-dot` and
`--confusion` use `--threads` to process record ranges in parallel.
Probability summaries include cross-model products. Choose one model with
`--factor-model` for confusion when the input stores several. Other
`tile-op` operations report unsupported input for this mode.

### Temporary Files

Use `--temp-dir DIR` to choose where `tile-op` stores temporary files. By default, it uses the output prefix's parent directory, or the current directory for a bare prefix or stdout output (`--out -`). The program removes the created temporary directory when it finishes normally, but if the program terminates with an error, the temporary directory needs to be manually cleaned up.

### Parallel Execution

Most `tile-op` subcommands accept `--threads N` (default `1`).

Use `--max-ram-gb N` to set a best-effort RAM target in decimal gigabytes for the operations below. Default `0` disables the target. The scheduler uses the estimated sizes of tiles, buffers, and other work to decide how many jobs to run together. For indivisible work such as encoding one destination tile or assembling a complex polygon, `tile-op` may warn and proceed even if its estimate exceeds the target.

The following operations parallelize tile-local work on supported indexed inputs:

- `--merge-emb`
- `--annotate-pts`
- `--prob-dot`
- `--confusion`
- `--write-mlt-pmtiles`, `--write-mvt-pmtiles`
- `--extract-region`, `--extract-region-geojson`
- `--smooth-top-labels`
- `--spatial-metrics`
- `--shell-surface`
- `--profile-one-factor-mask`
- `--soft-factor-mask`
- `--soft-mask-composition`
- `--hard-factor-mask`

Notes:

- PMTiles packaging paths honor `--threads`, including direct `--write-mlt-pmtiles` export and `--annotate-pts` / `--merge-emb + --annotate-pts` packaging.
- Some operations perform later reduction, polygon assembly, or final writeback serially.
- With weighted binary input, `--prob-dot` and `--confusion` parallelize
  accumulation across record ranges. Region extraction and TSV conversion run serially.
- With PMTiles input, `--prob-dot`, `--confusion`, and raster preparation
  decode selected tiles and accumulate partial results in parallel. One
  reader coalesces archive range reads and decompresses the tile payloads.
  Punkst merges partial results in tile order. Raster kernels use the same
  thread limit after preparation. Cell aggregation runs serially.
- For legacy indexed input, `--prob-dot` without `--merge-emb` has a serial
  fallback for bounded queries and non-seekable text inputs.

### Raster Resolution Override

Raster-style commands can optionally run on a coarser 2D grid than the source data by passing:

```bash
--raster-pixel-res <value>
```

Current supported commands:

- `--smooth-top-labels`
- `--spatial-metrics`
- `--shell-surface`
- `--profile-one-factor-mask`
- `--soft-factor-mask`
- `--hard-factor-mask`

Rules:

- the requested value is in the original coordinate units, the same units stored in the input header
- it must be strictly larger than and an integer times of the input `pixelResolution`
- all raster-like sizes and distances for the command remain in pixel units, but now refer to the overridden raster grid

This override is for raster-style coordinate-only commands only. It is not to be confused with `--pixel-res-override` and `--pixel-res-z-override` used by feature-specific (single molecule level) merge / annotate paths.

### Pixel Resolution Override For Raw Float Coordinates

Feature-specific inputs written with raw float coordinates do not always carry a usable integer-pixel resolution in the header. For commands that currently rely on a integer lattice for fast operations, `tile-op` needs to override the coordinate-to-pixel resolution:

```bash
--pixel-res-override <xy_res> [--pixel-res-z-override <z_res>]
```

where `xy_res` and `z_res` can be set to a safe small value like `0.001`, equivalent to rounding coordinates to the nearest nanometer if the original coordinates are in micron.

Current behavior:

- only allowed when the input stores original float coordinates
- `--pixel-res-z-override` requires `--pixel-res-override`; if only `--pixel-res-override` is provided for 3D input the same value is used for Z
- this override is used by feature-aware operations such as `--merge-emb`, `--annotate-pts`, `--annotate-cell`, and `--prob-dot`
- if a feature-aware merge-related workflow needs a raw-float main input that has no usable stored pixel resolution and `--pixel-res-override` is omitted, `tile-op` now warns and falls back to `0.001`
- when the main input uses this override in feature-aware merge / prob-dot workflows, the same effective resolution is propagated to auxiliary raw-float sources whose own resolution is unset

Unscaled integer-coordinate inputs do not use this override. They are treated as already being on an integer lattice.

### Print Index

To inspect the index of a tiled file (it prints one tile per line after the header, so could be quite long for large data):

```bash
punkst tile-op --print-index --in path/prefix [--binary]
```

### Fix fragmented Tiles

The output of `punkst pixel-decode` is organized into non-overlapping rectangular tiles that jointly cover the entire space, but the tiles do not fit into a regular grid.

If we would need to merge multiple sets of inference results or want to join the inference results with point level data, currently we have to reorganize the data to a regular grid first. (The tile size shoud be already stored in the input's index file (`path/prefix.index`), currently we don't support generic reorganization)

Note that this is **not** required for visualization `draw-pixel-factors`.

```bash
punkst tile-op --reorganize --in path/prefix [--binary] --out path/reorg_prefix
```

### Region Query

You can extract a spatial subset of a tiled file and write it out as another indexed tiled file.

Output:

- `path/prefix.region.tsv` or `path/prefix.region.bin`
- `path/prefix.region.index`

The output remains in regular tiled format even when the query region may partially overlap some tiles, and contains all and only tiles with at least one retained record.

#### Rectangle query

To extract all records inside one axis-aligned rectangle:

```bash
punkst tile-op --extract-region --in path/prefix [--binary] \
  --xmin 1000 --xmax 2000 --ymin 500 --ymax 1500 \
  --out path/prefix.region --threads 4
```

This keeps all records whose `(x, y)` coordinates fall inside the half-open rectangle `[xmin, xmax) x [ymin, ymax)`.

#### GeoJSON region query

To extract all records inside the union of multiple polygons:

```bash
punkst tile-op --extract-region-geojson path/region.geojson \
  --in path/prefix [--binary] \
  --out path/prefix.region --threads 4
```

Optional:

- `--extract-region-scale` controls the integer snapping scale used internally for polygon processing. Default is `10`, which corresponds to `0.1` units.
- `--zmin` and `--zmax` can be provided for 3D input to keep only records in `[zmin, zmax)`

**Requirements**

Tiled input data: GeoJSON region query currently only supports tiled inputs in **regular square tile mode** (see [Fix Fragmented Tiles](#fix-fragmented-tiles) below). The input can be either TSV or binary, but text input must be seekable, so stdin and gzipped streaming text input are not supported for this operation.

GeoJSON / JSON file: see [GeoJSON Region Input](../input/geojson-region.md) for requirements and polygon validity handling.

### Convert to TSV

To dump a binary tiled file to a plain TSV file:

```bash
punkst tile-op --dump-tsv --in path/prefix --binary --out path/prefix.dump
```

The output include `path/prefix.dump.tsv` and `path/prefix.dump.index`.

You can also stream TSV output to stdout with:

```bash
punkst tile-op --dump-tsv --in path/prefix --binary --out -
```

In stdout mode, no `.index` sidecar is written.

For single-molecule binary input, the dumped TSV includes one extra `feature` column decoded from the embedded dictionary in `path/prefix.index`:

```bash
punkst tile-op --dump-tsv --in path/prefix --binary --out path/prefix.dump
```

`--emb-prefix` is also supported for standalone `--dump-tsv`. The number of prefixes must match the number of result sets encoded in the input header. For example, if the input contains two result sets, `--emb-prefix pref1 pref2` renames the dumped columns to `pref1_K1, pref1_P1, ..., pref2_K1, pref2_P1, ...`.

`--dump-tsv` also supports GeoJSON filtering, and it can composes with the rectangle query set by `--xmin/--xmax/--ymin/--ymax`:

```bash
punkst tile-op --dump-tsv --in path/prefix --binary \
  --extract-region-geojson path/region.geojson \
  --xmin 1000 --xmax 2000 --ymin 500 --ymax 1500 \
  --out path/prefix.dump
```

In this mode:

- the rectangle query is applied first through the existing indexed `query(...)` path
- the GeoJSON filter is then evaluated only on tiles overlapping that rectangle
- the output TSV index header and per-tile entries reflect the records actually written

For 3D TSV dumping with GeoJSON, `--zmin/--zmax` are supported only together with `--extract-region-geojson`.

### Write PMTiles

`tile-op` can write point-only MLT- or MVT-backed PMTiles in EPSG:3857 coordinates. Use `--write-mlt-pmtiles` for MLT or `--write-mvt-pmtiles` for MVT.

A valid `--pmtiles-zoom` in `[0, 31]` is required for all PMTiles packaging modes. For the purpose of generating a max-zoom PMTiles for building a pyramid later with `pmpoint`, a typical setting is `--pmtiles-zoom 18`.

Use `--gzip-level N` to set the compression level for tile payloads in PMTiles. The default `-1` uses zlib's default `Z_DEFAULT_COMPRESSION`. Level `1` favors faster encoding, level `9` favors smaller payloads, and level `0` stores the payload in a gzip stream without compressing it.

#### Direct export from feature-bearing binary input

This path is for binary feature-bearing decode output such as:

- `punkst pixel-decode --single-feature-pixel`
- `punkst pixel-decode --single-molecule`

```bash
punkst tile-op --in path/pixel.smol --binary --write-mlt-pmtiles \
  --pmtiles-zoom 18 --encode-prob-min 0.01 --emb-prefix smol \
  --n-gene-bins 5 --feature-count-file path/transcripts.tiled.features.tsv \
  --out path/pixel.smol.z18 --threads 4
```

For MVT output, replace `--write-mlt-pmtiles` with `--write-mvt-pmtiles`.

Main points:

- this direct writer is used only when neither `--annotate-pts` nor `--merge-emb` is present
- direct PMTiles export requires feature-bearing binary input with top-K decode payloads generated by `pixel-decode`; plain TSV input is not supported
- geometry is always 2D point geometry; for 3D input, `z` is written as a normal property column
<!-- - feature names come from the embedded dictionary in the input `.index` -->
- PMTiles metadata records the total factor count `K`; multi-model PMTiles record `K` for each model when available
- if direct PMTiles export reads an already merged binary with multiple factor groups, provide `--Ks` with the total factor count for each group
- `--emb-prefix` can name exported `K/P` column groups, making them selectable later by `--pmtiles-factor-prefix`
- `--coord-scale` optionally scales `x/y` before EPSG:3857 packaging; if omitted, stored coordinates are used directly
- `--encode-prob-min` prunes later `K/P` pairs by writing them as null once `P2+` falls below the threshold; negative disables pruning
- `--encode-prob-eps` makes `P1` nullable and omits it when `P1 > 1 - eps`; non-positive disables this rule

Outputs:

- without gene-bin packaging: `path/out.pmtiles`
- with gene-bin packaging: `path/out_all.pmtiles`, `path/out_bin<id>.pmtiles`, `path/out.bin_counts.json`, and `path/out.pmtiles_index.tsv`

Gene-bin packaging is activated by either:

- `--gene-bin-info path/bins.json`
- `--feature-count-file path/features.tsv --n-gene-bins N`

If both are provided, `--gene-bin-info` takes precedence. The JSON can be generated ahead of time with `punkst gene-bins`.

When bins are derived from a feature-count TSV, the default mode is adaptive. `--n-gene-bins` is a cap, `--gene-bin-target-molecules` sets the target molecule budget per bin, and `--gene-bin-singleton-ratio` controls when high-count genes are assigned singleton bins. Use `--gene-bin-mode fixed` to reproduce the legacy fixed-bin assignment.

#### Annotate and package to PMTiles

`--annotate-pts` can package the annotated rows directly as PMTiles for both standard pixel decode input and feature-bearing single-molecule input:

```bash
punkst tile-op --in path/pixel.ann2d --binary \
  --annotate-pts path/transcripts --icol-x 0 --icol-y 1 \
  --icol-feature 2 --icol-count 3 \
  --write-mlt-pmtiles --pmtiles-zoom 18 --encode-prob-min 0.01 \
  --out path/pixel.ann2d.z18 --threads 4
```

For MVT output, use `--write-mvt-pmtiles` with the same annotate options.

This mode writes `feature` from the query TSV `--icol-feature` column and `ct` from `--icol-count`, then appends the annotated `K/P` columns. The main archive is always `path/out_all.pmtiles`; gene-bin side outputs are written only when gene-bin packaging is active.

You can also carry selected extra query TSV columns into the packaged PMTiles schema:

- `--ext-col-ints`
- `--ext-col-floats`
- `--ext-col-strs`
- `--null-other`

Each extra-column spec has the form `idx[:name[:nullval]]`:

- `idx` is the 0-based query TSV column index
- if `name` is omitted, the query TSV header supplies the property name
- if `nullval` is provided, that exact token is encoded as null and the property becomes nullable

Empty tab-delimited fields are preserved when parsing query TSV rows, so later columns do not shift. By default, empty string properties are written as empty strings. Use `--null-other NA` to replace empty string query properties with a fixed value in PMTiles output.

#### Merge, annotate, and package in one pass

`--merge-emb` can be combined with `--annotate-pts` and PMTiles packaging:

```bash
punkst tile-op --in path/pixel.smol --binary \
  --merge-emb path/pixel.bin --emb-prefix smol pix \
  --annotate-pts path/transcripts --icol-x 0 --icol-y 1 \
  --icol-feature 2 --icol-count 3 --icol-z 4 \
  --merge-keep-all --anno-keep-all \
  --write-mlt-pmtiles --pmtiles-zoom 18 --encode-prob-min 0.01 \
  --out path/pixel.merge.z18 --threads 4
```

For MVT output, use `--write-mvt-pmtiles`.

This follows the same merge and annotation rules described below, but writes PMTiles instead of TSV. The output is `path/out_all.pmtiles` plus optional gene-bin side outputs.

When PMTiles are written in the same command as `--merge-emb`, per-model factor counts are read from the source inference files automatically. When writing PMTiles later from an already merged binary, provide `--Ks K1 K2 ...` with one total factor count per group. Use `--emb-prefix` when the PMTiles should be selectable later by model id.

### Merge Multiple Inference Results

You can merge multiple inference files (e.g., from fitting different models) concerning the same spatial dataset into a single file. The main input (`--in`) defines the output lattice. Auxiliary inputs from `--merge-emb` are matched onto that lattice when they have the same tile size, the same or coarser resolution, and compatible dimensionality.

```bash
punkst tile-op --in path/result1 [--binary] \
  --merge-emb path/result2.tsv path/result3.bin --k2keep 3 1 2 \
  --out path/merged_result --binary-out --threads 4
```

`--merge-emb` - One or more other inference files (created by `pixel-decode`) to merge with the main input file. They can be in either TSV or binary format, but have to have proper index files stored ad `<prefix>.index`.

`--k2keep` - (Optional) A list of integers specifying how many top factors to keep from each source file (including the main input). If not provided, all top in the input files are kept.

`--binary-out` - (Optional) Save the merged output in binary format instead of TSV.

`--merge-keep-all-main` - (Optional) Keep all records from the main input and fill any unmatched auxiliary source slots with `(-1, 0)`. By default, merge keeps only records that match in every source.

`--merge-keep-all` - (Optional) Outer-style merge. Emit a merged record if any source matches, instead of requiring the main input or all sources. Missing source slots are filled with placeholders.

`--emb-prefix` - (Optional) Rename merged `(K, P)` columns per source. For example, `--k2keep 2 2 --emb-prefix rna atac` writes `rna_K1 rna_P1 rna_K2 rna_P2 atac_K1 atac_P1 atac_K2 atac_P2`.

`--null-k`, `--null-p` - (Optional, TSV output only) Override the placeholder text used for missing merged `(K, P)` pairs. Defaults are `-1` and `0`.

`--threads` - (Optional) Number of worker threads for tile-local merge processing.

In the above example, we keep top 3 factors from file `result1.bin` (or `.tsv`), top 1 from `result2.tsv`, and top 2 from `result3.bin`. If the specified number exceeds the number of factors available in the corresponding file, all factors in the file are kept.

To merge single-molecule data, the main input must be single-molecule. Matching then works as follows:

- if all inputs are single-molecule, records are matched by coordinate and feature index
- if the main input is single-molecule and some later auxiliary inputs are standard pixel outputs, those later inputs are treated as lower-resolution feature-agnostic records and can fan out to multiple feature-bearing main records at the same coordinate
- the merged output keeps the feature index

For single-molecule TSV merge output, the `feature` column is always written using the canonical merged feature dictionary embedded in the output index.

For raw-float feature-specific inputs, use `--pixel-res-override` (and `--pixel-res-z-override` for 3D when needed) if the inputs need an explicit lattice resolution for matching.

If the feature-bearing main input stores original float coordinates and has no usable pixel resolution in its header, omitting `--pixel-res-override` now triggers a warning and a default fallback to `0.001`. That effective resolution is then reused for auxiliary raw-float sources whose own resolution is unset.

Current restrictions:

- standalone `--merge-keep-all` with a 3D main input does not support 2D auxiliary sources
- standalone single-molecule `--merge-keep-all` requires all merged sources to carry feature indices

### Annotate Points with Inference Results

You can annotate a transcript file with the inference results. The query file is required to be generated by `punkst pts2tiles` with the same tile structure as the result file (since you normally run `pixel-decode` with the output from `pts2tiles` as the input), but you can apply `pts2tiles` to any TSV file that contains X, Y coordinates as two of its columns.

```bash
punkst tile-op --in path/prefix [--binary] \
  --annotate-pts path/transcripts --icol-x 0 --icol-y 1 \
  --out path/merged --threads 4
```

`--annotate-pts` - Prefix of the points file (the tool expects `<prefix>.tsv` and `<prefix>.index`) to be annotated.

`--icol-x` - 0-based column index for X coordinate in the points file.

`--icol-y` - 0-based column index for Y coordinate in the points file.

For single-molecule inputs, also provide:

- `--icol-feature` - 0-based column index of the feature-name column in the query TSV

Matching is then done by `(x, y, feature)` in 2D or `(x, y, z, feature)` in 3D.

For PMTiles packaging from `--annotate-pts`, also provide:

- `--icol-feature` - the packaged `feature` property comes from this query column
- `--icol-count` - the packaged `ct` property comes from this query column
- `--pmtiles-zoom` - output Web Mercator zoom level in `[0, 31]`

This applies both to single-molecule annotation and to the standard coordinate-only annotation path.

Optional PMTiles-only query properties:

- `--ext-col-ints`
- `--ext-col-floats`
- `--ext-col-strs`

Each uses `idx[:name[:nullval]]` and appends the selected query column as an integer, float, or string property in the packaged PMTiles output.

`--anno-keep-all` - (Optional) Keep all query records even when no annotation is found. Missing `(K, P)` pairs are written using the same placeholder rendering controlled by `--null-k` / `--null-p`.

`--emb-prefix` - (Optional) Rename the appended `(K, P)` columns. The number of prefixes must match the number of result sets encoded in the annotation source header. If the source is a legacy format without that header metadata, only one prefix is allowed.

`--threads` - (Optional) Number of worker threads for tile-local annotation.

`--out -` - (Optional) Write the annotated TSV to stdout instead of `path/out.tsv`. In stdout mode, no `.index` sidecar is written.

When `--write-mlt-pmtiles` is active, the output is PMTiles instead of TSV:

- always `path/out_all.pmtiles`
- optionally `path/out_bin<id>.pmtiles`, `path/out.bin_counts.json`, and `path/out.pmtiles_index.tsv` when gene-bin packaging is enabled

For raw-float feature-specific inputs, use `--pixel-res-override` if the inference file needs an explicit coordinate-to-pixel mapping resolution.

For combined `--merge-emb + --annotate-pts` in feature-bearing mode, the same fallback applies: if the main raw-float input has no usable stored pixel resolution and `--pixel-res-override` is omitted, `tile-op` warns and defaults to `0.001`.

For single-molecule annotate, unknown query feature names behave like unmatched records: they are skipped by default, and `--anno-keep-all` keeps the row and writes placeholder `(K, P)` pairs.

#### Merge and annotate in one step

You can also merge multiple inference sources and annotate the query TSV in one pass:

```bash
punkst tile-op --in ${opref1} --binary \
  --pixel-res-override 0.001 \
  --annotate-pts ${ptpref} --icol-x 0 --icol-y 1 --icol-feature 2 \
  --merge-emb ${opref2}.bin ${opref3}.bin \
  --k2keep 2 1 3 --emb-prefix pref1 pref2 pref3 \
  --merge-keep-all --anno-keep-all --null-k NA --null-p NA \
  --out ${opref} --threads ${threads}
```

(In the above example we assume at least one of the merged sources is from the single-molecule version of [`pixel-decode`](pixel-decode.md) so `--icol-feature` and `--pixel-res-override` are needed.)

This combined mode:

- without PMTiles packaging, output is TSV-only
- applies the same merge rules as standalone `--merge-emb`
- appends the merged `(K, P)` columns to each emitted query row
- supports `--merge-keep-all-main`, `--merge-keep-all`, `--emb-prefix`, `--null-k`, `--null-p`, and `--anno-keep-all`
- if one of the merged sources is feature-specific, `--icol-feature` is required and feature names are resolved from the embedded dictionaries

The same combined workflow also supports PMTiles packaging when `--write-mlt-pmtiles` and `--pmtiles-zoom` are provided. In that case the output is `path/out_all.pmtiles` plus optional gene-bin side outputs, and `--ext-col-*` can be used to carry selected query TSV columns into the packaged archive.

### Aggregate Results by Cell

Use `--pmtiles` to aggregate annotated molecules with cell IDs or assign them using a polygon PMTiles archive.
[PMTiles factor and cell summaries](pmtiles.md#summarize-factor-probabilities-and-cell-composition)

This operation aggregates pixel-level inference results at cell and subcellular compartment level, based on the (tiled) transcript file that contains cell/compartment annotations per transcript/pixel.
If your data is from CosMx, Xenium, or Visium MERSCOPE, you should have already run `punkst pts2tiles` on the raw transcript file which contains cell ID and possibly a column indicating if the transcript is nuclear or cytoplasmic. Then the tiled file should contain the necessary information.

```bash
punkst tile-op --annotate-cell --in path/result [--binary] \
  --annotate-pts path/transcripts_with_cells \
  --icol-x 0 --icol-y 1 --icol-c 5 --icol-s 6 \
  --out path/cellular_results
```

This command will summarize the factors for each cell ID found in `path/transcripts_with_cells.tsv`.

`--annotate-cell` - Flag to enable aggregation by cell.

`--annotate-pts` - Prefix of the points file (e.g. transcripts) containing cell annotations.

`--icol-x`, `--icol-y` - 0-based column indices for X and Y coordinates.

`--icol-z` - (Optional) 0-based column index for Z coordinate.

For single-molecule inputs, also provide:

- `--icol-feature` - 0-based feature-name column in the annotated query TSV

Matching is then done by coordinate plus feature before factor probabilities are aggregated per cell.

`--icol-c` - 0-based column index for the cell ID.

`--icol-s` - (Optional) 0-based column index for subcellular component annotations. If provided, results will be aggregated per-cell and per-component.

`--k-out` - (Optional) Number of top factors to include in the output for each cell/component. If not provided, the same number of in the input file is used.

`--max-cell-diameter` - (Optional) The maximum expected diameter of a cell in microns. Used for avoiding boundary effects as we process by tiles. Default is 50.

Output:

A TSV file `path/cellular_results.tsv` containing aggregated factor probabilities for each cell (and component, if specified).

A TSV file `path/cellular_results.pseudobulk.tsv` containing the sum of factor probabilities across each subcellular component. Useful for comparing global factor abundance between components.


### Compute Joint Probability Distributions

This operation sums pairwise products of the stored top-K posterior probabilities
within and across models. It operates at the pixel or single molecule level depending on the input.
To compare factors at different spatial resolutions, use the confusion matrix operation below.

Note: the pixel level factor probabilities are not to be interpreted as full Bayesian posterior probabilities as they are from approximated computation with mean-field variational inference.

Likely use cases: comparing factor sets; comparing factors with cell types.

Use `--in [--binary]` to provide input in the indexed TSV or binary format.
Use `--pmtiles` to provide input in the [PMTiles](pmtiles.md#summarize-factor-probabilities-and-cell-composition) format.
For indexed TSV, pass `--icol-count` with the zero-based count column
to weight each record by its molecule count. Indexed TSV without a selected
count column and legacy binary give records unit weight. Weighted binary
and PMTiles read stored counts.

Use `--geojson` to restrict any input format to a Polygon or MultiPolygon
ROI. Polygon boundaries are included and holes are honored. The four flags
`--xmin`, `--ymin`, `--xmax`, and `--ymax` specify a rectangle in native
coordinate units with inclusive lower bounds and exclusive upper bounds.
Supplying both filters selects their intersection. With `--prob-dot`,
`--pmtiles-roi` and `--extract-region-geojson` are aliases for `--geojson`.
An empty selection produces header-only probability tables.

#### Single Input

For a single inference result file:

```bash
punkst tile-op --prob-dot --in path/result [--binary] --out path/out_prefix --threads 4
```
Output:

- `path/out_prefix.marginal.tsv`: Marginal sums of probabilities (mass) for each factor. (This should be roughly the same as the auxilliary pseudobulk matrix from `pixel-decode`).

- `path/out_prefix.joint.tsv`: Sum of products for each pair of factors.

`--threads` sets the worker limit for PMTiles and weighted binary input
and for the parallel path on seekable indexed TSV or binary input.

If the file contains multiple sets of results (e.g. a merged file), the output is the same as the multi-input case below, where it stores marginal and within-model joint output for each source separately, and produces cross-source products (e.g., `path/out_prefix.0v1.cross.tsv`).

#### Restrict summaries to paired records

Use `--prob-dot-paired` with two models to select records that have a top
label (`K1`) in both models. The selection applies to the marginal, joint,
and cross-model summaries. All stored factor-probability pairs in each retained
record contribute by default. Set `--k2keep 3 3`, for example, to include only
the first three pairs per model.

```bash
punkst tile-op --in path/merged --binary --prob-dot --prob-dot-paired \
  --threads 4 --out path/paired
```

The paired option writes `<out>.coverage.tsv` with `total_count` for all
selected records and `both_count` for records with both top labels. These
totals use the same weights as the probability summaries. With
`--merge-emb`, Punkst applies the region to the primary input's original
coordinates. Both totals refer to selected records matched by the join.
An empty selection reports zero for both counts.
[PMTiles contingency table example](pmtiles.md#summarize-factor-probabilities-and-cell-composition)

#### Merging and Computing on the Fly

You can also compute these statistics while merging multiple inference result files on the fly, without writing the merged file to disk.

```bash
punkst tile-op --prob-dot --in path/result1 [--binary] \
  --merge-emb path/result2.tsv path/result3.bin \
  --out path/out_prefix --threads 4
```

This supports `--k2keep` to reduce the number of top-K factors used in each
source. When the primary input is a TSV without embedded feature indices,
`--icol-count` applies the primary record's count to the matching pair.

`--threads` - (Optional) Number of worker threads for shared-tile accumulation across input sources.

For this multi-input mode, either all inputs must be standard pixel outputs or all inputs must be single-molecule outputs. In the single-molecule case, records are matched by coordinate plus feature index.

Output:

- `path/out_prefix.0.marginal.tsv`, `path/out_prefix.1.marginal.tsv`, ... (one per input source)

- `path/out_prefix.0.joint.tsv`, ... (internal dot products for each source)

- `path/out_prefix.0v1.cross.tsv`, `path/out_prefix.0v2.cross.tsv`, ... (cross-source dot products with `log10pval` from a naive chi-squared 2x2 enrichment test)

### Compute Confusion Matrix

Use `--pmtiles` with one factor group to compute the matrix from point annotations stored in PMTiles.
[PMTiles factor and cell summaries](pmtiles.md#summarize-factor-probabilities-and-cell-composition)

This operation computes a confusion matrix of factors at a given spatial resolution. It divides the space into squares of a specified size, then builds a matrix of co-occurrences among factors.

```bash
punkst tile-op --confusion 10 --in path/result [--binary] --out path/out_prefix --threads 4
```

`--confusion` sets the side length of the square bins in the input's coordinate
units. Use `--confusion 0` to sum posterior products without binning. With
PMTiles or weighted binary input, those products are weighted by record count.

`--threads` sets the worker limit for indexed input and PMTiles. With PMTiles
or weighted binary input, it applies both with and without binning.

For single-molecule input, the feature index is ignored for the confusion definition itself, but every feature-bearing record still contributes to the accumulated matrix.

Output:

- `path/out_prefix.confusion.tsv`: A matrix of co-occurrence counts between factors.

### Denoise Top Labels

Use `--pmtiles` to smooth labels on an analysis raster built from pixel or molecule points.
[PMTiles raster input and resolution](pmtiles.md#analyze-raster-labels-and-factor-masks)

This is a heuristic denoising operation on the top-predicted factor labels for each pixel. It replace pixels where the predicted factor differs from most of its neighbors with the majority vote among its neighbors.
It is meant for the case where you projected categorical cell types at high resolution data where you do not expect to see much mixing of cell types at single pixel level.
The output is a new tiled data file where for each pixel, only the smoothed top factor is kept. (The output can be used as input for `tile-op`, so you can dump it to a tsv file or do other operations)

```bash
punkst tile-op --smooth-top-labels 2 --in path/result [--binary] \
  --out path/smoothed_result --threads 4
```

`--smooth-top-labels` - The number of rounds to perform the denoising operation. A value greater than 0 enables the operation. One or two rounds is usually sufficient.

Optional:

`fill-empty-islands` - fill isolated empty pixels if they are surrounded by consistent neighbors. Default is to leave empty pixels unchanged. This may be helpful if you would like to get statistics like area and perimeter/edge per cell type later using `tile-op --spatial-metrics`

`--raster-pixel-res` - (Optional) run smoothing on a coarser raster grid. The output header records the requested pixel resolution.

### Compute Basic Spatial Metrics

Use `--pmtiles` to compute metrics on an analysis raster built from pixel or molecule points.
[PMTiles raster input and resolution](pmtiles.md#analyze-raster-labels-and-factor-masks)

This is more interpretable for cell type/cluster projection (so the labels are categorical). It is recommended to denoise and fill in scattered empty pixels first with `tile-op --smooth-top-labels r --fill-empty-islands` (see above).

```bash
punkst tile-op --spatial-metrics --in path/result [--binary] \
  --out path/prefix --threads 4
```

The output includes two files:

- `path/prefix.stats.single.tsv` for per-channel (factor or cell type) metrics. Columns are:
    - channel index (`#k`)
    - total number of pixels (`area`)
    - total length of all pixel-to-pixel boundaries shared with other channels, including the explicit background channel `K` (`perim`)

The single-channel table includes one extra row with `#k = K`, representing empty/background area.

- `path/prefix.stats.pairwise.tsv` for pairwise metrics between channels. Let the areas and non-boundary perimeters a pair of channels be $A_k, P_k, A_l, P_l$, the columns are
    - channel indices for the pair (`#k`, `l`)
    - length of shared boundary $L_{kl}$ (`contact`)
    - $L_{kl} / (P_k + P_l - L_{kl})$ (`frac0`)
    - $L_{kl} / P_k$ (`frac1`)
    - $L_{kl} / P_l$ (`frac2`)
    - $L_{kl} / (A_k + A_l)$ (`density`)

### Shell and Surface Profiles

Use `--pmtiles` to compute profiles on an analysis raster built from pixel or molecule points.
[PMTiles raster input and resolution](pmtiles.md#analyze-raster-labels-and-factor-masks)

Profile the factor composition in the immediate neighborhood of a factor, and pairwise spatial proximity between factors.

Here we only use the top predicted factor for each pixel, so the masks for factors are mutually exclusive.

Shell composition: consider each focal factor as defining a binary mask, we first find the contour of each patch (connected component) of the foreground of the mask, a shell is defined as the set of pixels within a certain distance from the contour. For each of the specified shell radii, we report the composition of other factors within the shell.

Surface distance: for each pair of factors, we compute a histogram of the distance from pixels of one factor to the nearest pixel of the other factor, and vice versa. This is a directional measure of spatial proximity between factors. It is approximated for efficiency and robustness by first extracting boundaries of the factor masks, then computing the distance from each boundary pixel to the nearest pixel on the other factor's boundary. The output is a histogram of these distances for each pair of factors with bin size `1` and up to the specified maximum distance.

**CAUTION**: all length and area parameters are in pixel units because this operation views the data as a rasterized image. By default those pixels are the input pixels. If you pass `--raster-pixel-res`, the same parameters are interpreted on that coarser raster grid instead.

```bash
punkst tile-op --shell-surface --in path/result [--binary] \
  --shell-radii 5 10 20 --surface-dmax 25 \
  --cc-min-size 25 --spatial-min-pix-per-tile-label 20 \
  --out path/out_prefix --threads 4
```

`--shell-surface` - run shell occupancy and surface distance profiling.

`--shell-radii` - one or more shell radii (in pixels, NOT microns) for occupancy reporting.

`--surface-dmax` - maximum distance bin (in pixels) for the surface-distance histogram.

`--cc-min-size` - minimum connected-component size (number of pixels) used for boundary seed filtering.

`--spatial-min-pix-per-tile-label` - require at least this many pixels of a label within a tile before that tile contributes to this label's boundary construction.

`--raster-pixel-res` - (Optional) run shell and surface profiling on a coarser raster grid.

Output:

- `path/out_prefix.shell.tsv`: shell occupancy summary with columns
    - focal label (`#K_focal`)
    - other label (`K2`)
    - radius (`r`)
    - number of `K2` pixels within distance `r` from boundary of focal label (`n_within`)
    - total number of `K2` pixels (`n_K2_total`)

- `path/out_prefix.surface.tsv`: directional surface-distance histogram with columns
    - source label (`#from_K1`)
    - target label (`to_K2`)
    - distance bin (`d`)
    - number of `K1` boundary pixels that find the neraest boundary of `K2` at distance `d` (`count`)

### Profile the area covered by one focal factor

Use `--pmtiles` to profile a factor on an analysis raster built from pixel or molecule points.
[PMTiles raster input and resolution](pmtiles.md#analyze-raster-labels-and-factor-masks)

Build a raster mask for one focal factor using local neighborhood probability mass, optionally remove isolated small spots/patches, then report the factor composition inside the mask. Optionally, it then creates a soft mask for each of the factors with a high total probability mass inside the focal mask and calculate pairwise overlaps among the focal and selected factor masks.
(It currently does not output the boundaries. See `--soft-factor-mask` below for that)

```bash
punkst tile-op --profile-one-factor-mask --in path/result [--binary] \
  --focal-k 7 --mask-radius 2 --mask-threshold 0.35 \
  --mask-min-frac 0.05 --mask-min-component-area 20 \
  --out path/out_prefix --threads 4
```

Main parameters:

- `--focal-k` - focal factor index.
- `--mask-radius` - size `r` (in pixel units) defining the `(2r+1) x (2r+1)` neighborhood.
- `--mask-threshold` - threshold on the focal factor neighborhood score.
- `--mask-min-frac` - keep a secondary factor if its mass inside the focal mask exceeds this fraction of the total focal-mask mass.
- `--mask-min-pixel-prob` - optional per-pixel cutoff used only when constructing masks from factor probabilities.
- `--mask-morphology` - optional post-threshold morphology sequence. Each value is an odd kernel size with sign indicating the operation: positive for dilation, negative for erosion. For example, `--mask-morphology 5 -3`.
- `--mask-min-component-area` - optional 4-connected component size cutoff applied independently within each tile after thresholding.
- `--raster-pixel-res` - (Optional) run the mask construction and overlap profiling on a coarser raster grid.

Output:

- `path/out_prefix.factor_hist.tsv`: factor histogram for both the focal mask and the full processed region with columns
    - factor index (`k`)
    - total mass inside the focal mask (`mass_in_mask`)
    - fraction of the total focal-mask mass (`frac_in_mask`)
    - total mass in the full processed region (`mass_global`)
    - fraction of the total global mass (`frac_global`)

- `path/out_prefix.pairwise.tsv`: pairwise overlap summary for the selected factor set `{focal_k} U {significant secondary factors}` with columns
    - factor indices (`k1`, `k2`)
    - mask areas (`area1_pix`, `area2_pix`)
    - area intersection (`area_ovlp_pix`)
    - directional area overlap fractions (`area_ovlp_f1`, `area_ovlp_f2`)
    - area Jaccard (`area_jaccard`)
    - factor-specific mass in the intersection (`mass1_in_ovlp`, `mass2_in_ovlp`)
    - directional mass overlap fractions relative to each factor's total global mass (`mass_ovlp_f1`, `mass_ovlp_f2`)

### Soft factor mask

Use `--pmtiles` to build soft masks from factor-annotated pixels or molecules.
[PMTiles raster input and resolution](pmtiles.md#analyze-raster-labels-and-factor-masks)

Build a soft binary mask for every factor, optionally remove small connected components, and write global summaries. By default this also polygonizes the kept mask and exports one GeoJSON `MultiPolygon` feature per factor; use `--skip-boundaries` to disable geometry export.

```bash
punkst tile-op --soft-factor-mask --in path/result [--binary] \
  --mask-radius 2 --mask-threshold 0.35 \
  --mask-min-pixel-prob 0.01 --mask-min-tile-mass 2 \
  --mask-min-component-area 20 --mask-min-hole-area 4 \
  --mask-simplify 2 --out path/out_prefix --threads 4
```

Main parameters:

- `--mask-radius` - size `r` (in pixel units) defining the `(2r+1) x (2r+1)` neighborhood.
- `--mask-threshold` - threshold on the factor probabilities averaged over the observed pixels in the neighborhood. Pixels with no observation do not contribute to the denominator. For an empty center pixel, if at most 2 of its 4 direct neighbors are observed, it is excluded immediately; otherwise it is evaluated by the same mass-based rule as any other pixel. The window must also contain at least total factor mass `1.0`.
- `--mask-min-pixel-prob` - ignore sparse factor entries below this per-pixel probability before mask construction.
- `--mask-morphology` - optional post-threshold morphology sequence. Each value is an odd kernel size with sign indicating the operation: positive for dilation, negative for erosion. For example, `--mask-morphology 5 -3`.
- `--mask-min-tile-mass` - skip a factor in a tile if its retained sparse mass in that tile is below this threshold.
- `--mask-min-component-area` - legacy-named cutoff applied independently within each tile after thresholding; in `--soft-factor-mask` it is compared against the total raw factor mass in each 4-connected component, not the pixel area.
- `--mask-min-hole-area` - drop holes smaller than this area from the polygon output.
- `--mask-simplify` - optional [Clipper2 SimplifyPaths](https://www.angusj.com/clipper2/Docs/Units/Clipper/Functions/SimplifyPaths.htm) tolerance; `0` keeps the exact raster-derived boundary after collinear trimming (which may have staircase-like boundaries due to rasterization). The unit is in pixel.
- `--skip-boundaries` - skip GeoJSON generation and write only the summary tables.
- `--template-geojson` - optional template GeoJSON file. When provided, `tile-op` still writes the generic `FeatureCollection` GeoJSON and also writes one extra GeoJSON file per factor. The template's top-level metadata is preserved, `title` is set to the factor index, and the GeoJSON payload is replaced with a single factor-specific feature/geometry in a GeoJSON-valid way.
- `--template-out-prefix` - optional output prefix for the per-factor template-derived GeoJSON files. Defaults to `--out`.
- `--raster-pixel-res` - (Optional) run mask construction and polygonization on a coarser raster grid.

Output:

- `path/out_prefix.factor_summary.tsv`: per-factor summary with columns
    - factor index (`k`)
    - number of tiles where the factor passed `--mask-min-tile-mass` (`n_tiles`)
    - total kept soft-mask area in pixels (`mask_area_pix`)
    - number of final connected components after seam merge (`n_components`)

- `path/out_prefix.component_hist.tsv`: final component-size histogram with columns
    - factor index (`k`)
    - component size (`size`)
    - number of components with that size (`n_components`)

- `path/out_prefix.geojson`: optional `FeatureCollection` containing one `MultiPolygon` feature per factor with properties
    - factor index (`Factor`)
    - number of contributing tiles (`n_tiles`)
    - total kept mask area in pixels (`mask_area_pix`)
    - number of final connected components (`n_components`)

- `path/out_prefix.k<factor>.geojson`: optional per-factor GeoJSON files written only when `--template-geojson` is provided. If `--template-out-prefix` is set, that prefix is used instead of `out_prefix`. Each file preserves the template's top-level metadata, sets `title` to the factor index, and replaces the template's GeoJSON payload with the corresponding per-factor boundary.

### Soft mask composition

Use `--pmtiles` for the factor-annotated points and supply the mask GeoJSON with `--soft-mask-composition`.
[PMTiles raster input and resolution](pmtiles.md#analyze-raster-labels-and-factor-masks)

Read the joined GeoJSON produced by `--soft-factor-mask`, treat each feature as one focal-factor mask, and compute the factor composition inside each mask as well as globally over the full processed input. Masks may overlap, so one pixel can contribute to multiple focal-mask histograms.

```bash
punkst tile-op --soft-mask-composition path/out_prefix.geojson \
  --soft-mask-composition-focal 3 7 \
  --in path/result [--binary] \
  --out path/out_prefix --threads 4 \
  --soft-mask-composition-skip-global
```

Main parameters:

- `--soft-mask-composition` - path to the joined GeoJSON written by `--soft-factor-mask`.
- `--soft-mask-composition-focal` - optional subset of focal factor IDs to profile from the GeoJSON. If not provided, all valid factor masks will be profiled. Duplicate IDs are ignored with a warning. By default, the global histogram is included in the output.
- `--soft-mask-composition-skip-global` - skip the full-input global histogram. This also avoids scanning tiles that do not intersect any selected mask, which can improve throughput when the masks cover only a small fraction of the input.

Output:

- `path/out_prefix.mask_composition.tsv`: mask factor histograms and, unless skipped, the global factor histogram, with columns
    - focal factor index (`k_focal`)
    - factor index (`k`)
    - total probability mass (`mass`)
    - fraction of the total mass for that focal mask (`frac`)

For the global histogram block, `k_focal` is written as `-1`. If `--soft-mask-composition-skip-global` is set, this global block is omitted.

### Hard factor mask

Use `--pmtiles` to build hard masks from factor-annotated pixels or molecules.
[PMTiles raster input and resolution](pmtiles.md#analyze-raster-labels-and-factor-masks)

Build per-label hard masks from the top predicted factor at each raster pixel, merge connected components across tile boundaries, and write global summaries. By default this also writes one GeoJSON `MultiPolygon` feature per factor; use `--skip-boundaries` to disable boundary extraction and write only the summaries.

```bash
punkst tile-op --hard-factor-mask --in path/result [--binary] \
  --cc-min-size 25 --out path/out_prefix --threads 4
```

Main parameters:

- `--cc-min-size` - minimum final connected-component size retained in the summaries and GeoJSON.
- `--skip-boundaries` - skip GeoJSON generation and write only the summary tables.
- `--template-geojson` - optional template GeoJSON file. When provided, `tile-op` still writes the generic `FeatureCollection` GeoJSON and also writes one extra GeoJSON file per factor. The template's top-level metadata is preserved, `title` is set to the factor index, and the GeoJSON payload is replaced with a single factor-specific feature/geometry in a GeoJSON-valid way.
- `--template-out-prefix` - optional output prefix for the per-factor template-derived GeoJSON files. Defaults to `--out`.
- `--raster-pixel-res` - (Optional) build the hard-label raster and connected components on a coarser grid.

Output:

- `path/out_prefix.factor_summary.tsv`: per-factor summary with columns
    - factor index (`k`)
    - number of tiles containing the factor (`n_tiles`)
    - total retained mask area in pixels (`mask_area_pix`)
    - number of retained final connected components (`n_components`)

- `path/out_prefix.component_hist.tsv`: retained component-size histogram with columns
    - factor index (`k`)
    - component size (`size`)
    - number of components with that size (`n_components`)

- `path/out_prefix.geojson`: optional `FeatureCollection` containing one `MultiPolygon` feature per factor with properties
    - factor index (`Factor`)
    - number of contributing tiles (`n_tiles`)
    - total retained mask area in pixels (`mask_area_pix`)
    - number of retained final connected components (`n_components`)

- `path/out_prefix.k<factor>.geojson`: optional per-factor GeoJSON files written only when `--template-geojson` is provided. If `--template-out-prefix` is set, that prefix is used instead of `out_prefix`. Each file preserves the template's top-level metadata, sets `title` to the factor index, and replaces the template's GeoJSON payload with the corresponding per-factor boundary.
