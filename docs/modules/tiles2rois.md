# tiles2rois

**`tiles2rois` aggregates transcript counts into polygonal ROIs.**

Choose a transcript point source.

- `--in-tsv` and `--in-index` read the tiled transcript TSV and index.
- `--in-bin` and `--in-index` read weighted binary or legacy indexed binary
  with an embedded feature dictionary.
- `--pmtiles molecules.pmtiles` reads the point archive.
  [PMTiles region aggregation examples](pmtiles.md#aggregate-molecules-by-region-or-grid)

Choose exactly one polygon source for the regions of interest (ROIs).

- `--geojson regions.geojson` reads a GeoJSON `Feature` or
  `FeatureCollection` with `Polygon` or `MultiPolygon` geometries.
- `--pmtiles-domain cells.pmtiles` reads polygon geometries from a PMTiles
  archive, such as cells or hexagons. Polygons require a stable ID.
  `--pmtiles-domain-id-field` selects the ID property and
  `--pmtiles-domain-layer` selects the polygon layer. Pieces with the same ID
  are combined into one ROI.

Points and polygons must use the same coordinate system. A transcript
contributes to each ROI it falls within. Use `--roi-pool-id NAME` to
report one region named `NAME` for the union of all supplied polygons.
Each record contributes once to the union, even when it overlaps several ROIs.

## Basic Usage

```bash
punkst tiles2rois \
  --in-tsv ${path}/transcripts.tiled.tsv \
  --in-index ${path}/transcripts.tiled.index \
  --geojson ${path}/roi_geometries.geojson \
  --geojson-id-prop title \
  --geojson-scale 100 \
  --icol-x 0 --icol-y 1 --icol-feature 3 --icol-count 4 \
  --feature-dict ${path}/features.txt \
  --out ${path}/roi_counts \
  --threads ${threads}
```

This writes:

- `${path}/roi_counts.tsv`
- `${path}/roi_counts.json`
- `${path}/roi_counts.count_hist.tsv`

## Parameters

`--out` sets the output prefix. The command appends `.tsv`, `.json`, and
`.count_hist.tsv`.

For indexed TSV, `--icol-x`, `--icol-y`, `--icol-feature`, and
`--icol-count` set the zero-based columns for coordinates, gene, and
molecule count. The command recognizes headers with `x`, `y`, `gene`
or `feature`, and `count` or `ct`. Each transcript row contributes a count
of 1 when no count column is available.

`--feature-dict` specifies an ordered list of feature names, one per line.
Only features present in the dictionary are included when it is supplied.

`--geojson-id-prop` selects the GeoJSON property used as the ROI ID.
The default is `title`.

`--geojson-scale` sets the precision of the region geometry for all point
inputs. Vertices are rounded to a multiple of `1 / scale` coordinate units.
The default is `100`.

`--min-count` emits an ROI in all output tables if at least one feature
reaches the threshold. The default is `1`. Use `--min-count 0` to
include empty ROIs.

`--threads` specifies the number of worker threads.

## Factor summaries

Factor summaries are available for any input containing ranked
factor-probability pairs. Use `--factor-model` with the K/P column prefix
for indexed TSV, the stored model name for weighted binary, or the zero-based
model index for legacy binary. For PMTiles, `--pmtiles-factor-prefix` also
selects one or more models. Supply one full factor count per model with
`--K` when it is absent from the index, and always for PMTiles.

The factor table `<out>.factor_counts.tsv` and the gene-by-factor table
`<out>.gene_factor_counts.tsv` report molecule counts by top label
(`hard_count`) and the sum of count times posterior probability for
each factor (`soft_mass`).

A rank is the position of a stored factor-probability pair for a record.
`K1/P1` is rank 1 and `K2/P2` is rank 2. Use `--roi-max-rank N` to sum
posterior mass from positions 1 through `N`. The default, `0`, includes
all stored positions. Hard assignment always uses `K1`.

Use `--roi-top-rank` to add `p1_mass`, the sum of count times P1 for
records with the given top label, and `hard_records`, the unweighted
number of records with that label. The factor table also includes
`total_records`. Its row with factor ID `.` reports unassigned counts.

## GeoJSON Handling

All ROI geometries are loaded before processing. `tiles2rois` first filters input tiles by the bounding box covering all ROIs, then tests transcripts only against candidate ROIs that overlap each tile.

For each GeoJSON feature:

- `Polygon` and `MultiPolygon` are supported.
- The first ring is the exterior and subsequent rings define holes.
- Multiple polygons within one `MultiPolygon` are unioned.
- Overlapping ROIs are allowed; a transcript inside multiple ROIs contributes to each ROI.

## Output Format

The main output `<prefix>.tsv` is a sparse tab-delimited file. Each line has:

```text
roi_id    x    y    nFeature    totalCount    feature count ...
```

`roi_id` is the polygon ID or the name provided by `--roi-pool-id`.

`x` and `y` are the center of the prepared ROI bounding box.

`nFeature` is the number of nonzero features in the ROI.

`totalCount` is the total count across all features in the ROI.

Each remaining token is a sparse `feature_index count` pair. Feature indices are 0-based and follow `--feature-dict` when provided.

The metadata file `<prefix>.json` records the polygon source, geometry settings, feature dictionary, and output counts.
It sets `offset_data` to `3`, so downstream unit-file readers treat `roi_id`, `x`, and `y` as info columns and parse `nFeature totalCount` as the single count modality.

The histogram file `<prefix>.count_hist.tsv` summarizes total counts per emitted ROI.

## Notes

`tiles2rois` is currently 2D only.

Output row order is not guaranteed.
