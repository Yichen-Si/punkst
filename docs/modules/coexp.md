# Gene co-occurrence and marker selection

**`cooccurrence` computes gene co-occurrence within a specified radius and `coloc2markers` selects markers from the co-occurrence matrix.**

## co-occurrence

`cooccurrence` counts ordered pairs of records within analysis windows.
Both records must be in the same window and within the selected region.
Self-pairs are included. A radius of 20 includes pairs at distance 20.

### Inputs

Use one of the following point inputs.

- `--in-tsv` and `--in-index` read an indexed TSV, for example from `pts2tiles`.
  The command recognizes headers with `x`, `y`, `gene` or `feature`, and
  `count` or `ct`. Use `--icol-x`, `--icol-y`, `--icol-feature`, and
  `--icol-val` to set zero-based column positions. Records have unit count
  when no count column is available.
- `--in-bin` and `--in-index` read weighted binary or legacy indexed binary.
  Gene analysis requires a feature dictionary embedded in the binary index.
- `--pmtiles` reads [PMTiles point data](pmtiles.md#measure-gene-co-occurrence).

Use `--feature-dict` to supply an ordered list of genes to include. Without
it, the command discovers labels from the selected records. Numeric gene IDs
are preserved when all the labels are integer IDs.

Gene labels are used by default. For hard factor labels, use
`--factor-model` to select a model. Use the K/P column prefix for indexed TSV,
the stored model name for weighted binary, or the zero-based model index
for legacy binary. For PMTiles, `--pmtiles-factor-prefix` also selects the
model. Supply the full factor count with `--K` when it is absent from the
index, and always for PMTiles. Factor analysis includes records with a
valid first-ranked K/P pair.

### Regions and windows

`--geojson` restricts eligible records to a polygon ROI. `--pmtiles-roi`
is an alias. `--bounding-boxes` accepts one or more rectangles specified
as `xmin ymin xmax ymax` in coordinate units. Multiple rectangles select
their union. If you supply both types of region, records must fall in both
selections.

`--window-size` sets the width of square analysis windows in the point
coordinate units. With an explicit size, `--window-origin X Y` sets the
grid origin and defaults to `0 0`. Use the same size and origin to align
windows across datasets or input formats. By default the window grid matches
the regular indexed tile grid, uses 500 coordinate units from origin `0 0`
for irregular indexed blocks, or groups PMTiles tiles into squares with
width nearest 500 coordinate units. A PMTiles window is at least one tile
wide at the selected zoom.

### One radius

```bash
punkst cooccurrence --in-tsv tiles.tsv --in-index tiles.index \
  --feature-dict features.tsv --icol-x 0 --icol-y 1 --icol-feature 2 --icol-val 3 \
  --radius 15 --halflife 10 --binary --threads 4 --out cooccurrence
```

`--radius` reports counts pooled across the windows in one co-occurrence
matrix. `--weight-by-count` weights each pair by the product of the two
molecule counts. `--halflife` also applies distance decay so a pair at
the given distance has half its weight. `--min-neighbor` requires a
minimum number of records within the radius for each starting record,
including itself, and defaults to 1. `--local-min` drops pair counts
below the specified value within each window and defaults to 0.
`--threads` sets the worker limit.

- `<out>.mtx.tsv` or `<out>.mtx.bin` contains the sparse matrix. Dense matrices
  use `<out>.dense.tsv` or `<out>.dense.bin`. Use `--binary` for binary output.
- `<out>.marginals.tsv` contains the feature index and name, total molecule
  count, number of input records, number of records that pass the neighbor
  threshold, and sum of their neighbor counts.
- `<out>.windows.json` records the effective size and origin, radii, number of
  populated windows processed, and the PMTiles zoom when applicable.

Use `merge-mtx` to add co-occurrence matrices with a shared feature index.

```bash
punkst merge-mtx --in-list mtx_list.txt --binary --binary-output \
  --shared-nrows "$M" --threads 4 --out cooccur.merged
```

### Windowed co-occurrence

Pass `--radii` with strictly increasing distances to report counts for
disjoint distance rings with inclusive upper bounds. For example, radii
5 and 10 report distances from zero through 5 in the first ring, then
distances greater than 5 through 10 in the second. Each window's marginal
label counts allow downstream analyses to compare observed co-occurrence with
expectations based on local label composition.

```bash
punkst cooccurrence --pmtiles molecules.pmtiles --geojson crop.geojson \
  --radii 5 10 20 --window-size 250 --window-origin 0 0 \
  --weight-by-count --threads 4 --out neighborhoods
```

- `<out>.window_pairs.tsv` contains counts by window, distance ring, and
  ordered label pair. Sum the rings through a radius to get cumulative counts.
- `<out>.window_marginals.tsv` contains record and molecule counts per
  window and label.
- `<out>.windows.json` records the effective grid and radii. The window indices
  are `floor((x - origin_x)/width)` and `floor((y - origin_y)/width)`.
  Use `--temp-dir` to choose the scratch directory when a window spans
  parts of multiple input blocks.

## coloc2markers

The `coloc2markers` command selects optimal marker features from a co-occurrence matrix generated by the `cooccurrence` command. It can optionally find neighbors for selected or specified markers and recover the corresponding expression profiles.

### Usage

Just finding markers:
```bash
punkst coloc2markers --input out.mtx.bin --binary --info out.marginals.tsv \
--out ./markers --K 24 --neighbors 10
```

Recovering gene expression profiles around each set of markers:
```bash
punkst coloc2markers --input out.mtx.bin --binary --info out.marginals.tsv \
--out ./markers --K 24 --neighbors 10 --recover-factors --weight-by-counts --threads 4
```

#### Required

`--input` - Input co-occurrence matrix (binary or TSV format) from the `cooccurrence` command.

`--info` - Input gene/feature information file from the `cooccurrence` command.

`--K` - Number of markers to select. Note that marker selection is deterministic and sequential, so the set of markers generated with small `K` is almost certainly contained in the set generated with a larger `K`. Specifying a large `K` then trim down to the desired number is perhaps recommended.

`--out` - Output prefix for generated files.

#### Optional

`--binary` - Specify that input matrix is in binary format. Default: false (assumes TSV).

`--value-bytes` - Number of bytes per value in binary matrix. Default: 8, match with the output from `cooccurrence`. Only used with `--binary`.

`--min-count` - Minimum count for a feature to be considered as a marker. This should be a reaonably large number, otherwise the results are driven by rare genes.

`--fixed` - List of markers that must be included in the selection (strings, separated by spaces). Currently assume the input are distinct markers.

`--find-neighbors` - Find neighbors (often co-localized genes) for each selected marker.

`--neighbors` - Number of top neighbors to find for each marker. Default: 10. Can be used instead of flag `--find-neighbors`.

`--neighbor-max-rank-fraction` - Maximum rank (in terms of the quantile/fraction among all genes) to consider for mutual neighbors. Default: 0.1, meaning that if gene A is among the top 10% of genes to be around conditional on observing gene B, but gene B is not among the top 10%, say among the bottom 50% of genes to be observed around gene A, then they are not considered as neighbors.

##### Recover factors

`--recover-factors` - Recover underlying factors from the co-occurrence matrix after marker selection.

`--threads` - Number of threads to use for factor recovery. Default: -1 (auto). Only used with `--recover-factors`.

`--max-iter` - Maximum iterations for factor recovery. Default: 500.

`--tol` - Convergence tolerance for factor recovery. Default: 1e-6.

`--weight-by-counts` - Weight factors by gene counts. Default: false.

`--verbose` - Verbosity level for output messages. Default: 0.

### Output files

- `{prefix}.top.tsv` - List of selected markers

- if `--find-neighbors` or `--neighbors` is used:
    - `{prefix}.pairs.tsv` - Detailed pairwise relationships. Columns: index, name of gene 1, total count of gene 1, name of gene 2, total count of gene 2, (weighted) proportion of gene 2 in gene 1's neighbors, vice versa, rank of gene 2 as gene 1's neighbor, vice versa.
    - `{prefix}.short.txt` - Compact neighbor lists. The first gene on each line is the selected marker, followed by its neighbors.

- if `--recover-factors` is used: `{prefix}.factors.tsv` for recovered factor matrix.
