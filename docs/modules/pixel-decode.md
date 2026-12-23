# pixel-decode

## Overview

`pixel-decode` projects a trained factor model onto the space and annotates each pixel/voxel/molecule with the top factors and their probabilities. In standard mode, the inference is done at pixel or voxel level. In the feature-specific modes, the inference is feature-specific even at the same location.

In all cases, the input is the x-y tiled data created by `pts2tiles`.

Basic usage in pixel mode:
```bash
punkst pixel-decode --model ${path}/model.tsv \
--in-tsv ${path}/transcripts.tiled.tsv --in-index ${path}/transcripts.tiled.index \
--temp-dir ${tmpdir} --out-pref ${out_prefix} --output-binary \
--icol-x 0 --icol-y 1 --icol-feature 2 --icol-val 3 \
--hex-grid-dist 12 --n-moves 2 \
--pixel-res 0.5 --threads ${threads} --seed 1
```

Basic usage in single-molecule mode:
```bash
punkst pixel-decode --model ${path}/model.tsv --single-molecule \
--in-tsv ${path}/transcripts.tiled.tsv --in-index ${path}/transcripts.tiled.index \
--temp-dir ${tmpdir} --out-pref ${out_prefix} --output-binary \
--icol-x 0 --icol-y 1 --icol-feature 2 --icol-val 3 \
--hex-grid-dist 12 --n-moves 2 \
--threads ${threads} --seed 1
```

The main inference result in this example is written to `${out_prefix}.bin` together with `${out_prefix}.index`. The output are organized in regular square tiles for efficient downstream analysis (see [tile-op](tileop.md)).

## Inference Modes

There are three inference modes:

- pixel mode jointly considers all observations in the same pixel or voxel and compute one probability distribution over factors per pixel/voxel.
- `--single-feature-pixel` still collapses the raw data by analysis resolution, but may assign different factor probabilities to features within the same pixel or voxel
- `--single-molecule` does not collapse the data before inference; each accepted input record is treated on its own

In both feature-specific modes, different features are considered separately even if they have the same location. Use the feature-specific modes if your factors are closer to **transcriptional programs** than (categorical) cell types or clusters.

Caution: for Visium HD, where the resolution is 2μm, only `--single-feature-pixel` is valid.


Output differences:

- `--single-feature-pixel` writes integer pixel or voxel coordinates plus one extra `uint32_t featureIdx`
- `--single-molecule` writes raw float coordinates plus one extra `uint32_t featureIdx`

Current restrictions for both `--single-feature-pixel` and `--single-molecule`:

- requires `--output-binary`
- does not support `--output-original`
- does not support `--output-bg-prob-expand`, `--ext-col-ints`, `--ext-col-floats`, or `--ext-col-strs`
- does not support extended or weighted parser modes

## Parallelism and memory

`pixel-decode` processes the data by tiles in parallel. `--threads` sets the
total number of threads; by default each thread works on one tile at a time so the peak memory scales with the number of threads. There are two options to control the number of threads and the peak memory usage separately:
- `--max-concurrent-tiles` limits the number of tiles that can be processed simultaneously. For example, `--threads 8 --max-concurrent-tiles 2` allows two active tiles and allocate the remaining threads to within-tile parallelization.
- `--max-ram-gb` sets a best-effort RAM target; it is **not** a hard limit.
  The scheduler uses indexed record counts and input bytes, model dimensions, tracked
  allocations, and process RSS on Linux/macOS. A genuinely oversized job can still
  run alone with a warning. If RSS queries fail, the scheduler falls back to allocation estimates.

The two options are intended to be used separately, but both apply when set simultaneously.

- `--profile-e-step` and `--profile-scheduler` are for developers.

## Required Parameters

`--in-tsv` - Specifies the tiled data created by `pts2tiles`.

`--in-index` - Specifies the index file created by `pts2tiles`.

`--icol-x`, `--icol-y` - Specify the columns with X and Y coordinates (0-based).

`--icol-feature` - Specifies the column index for feature (0-based).

`--icol-val` - Specifies the column index for count/value (0-based).

`--model` - Specifies the model file where the first column contains feature names and the subsequent columns contain the parameters for each factor. The format should match that created by `topic-model`.

`--temp-dir` - Specifies the directory used for temporary files. Required unless `--in-memory` is set.

**Output specification** - One of these must be provided:
`--out-pref` - Specifies the output prefix for all output files.

`--out` - (Deprecated, for backward compatibility) Specifies the output file.

**Hexagon grid parameters** for 2D and thin 3D, one of these must be provided:

`--hex-size` - Specifies the size (side length) of the hexagons for initializing anchors.

`--hex-grid-dist` - Specifies center-to-center distance in the axial coordinate system used to place anchors. Equals `hex-size * sqrt(3)`.

**Anchor spacing parameters**
`--anchor-dist` - Specifies the distance between adjacent anchors. Required for standard 3D. In 2D and thin 3D, it can be provided directly instead of `--n-moves`.

`--n-moves` - (For 2D and thin-3D) Specifies the number of sliding moves in each axis to generate the anchors. If `--n-moves` is `n`, `anchor-dist` equals `hex-grid-dist` / `n`.

## Optional Parameters

### Input Parameters

`--coords-are-int` - If set, indicates that the coordinates are integers; otherwise, they are treated as floating point values.

`--icol-z` - Column index for the z coordinate (0-based). Requires either
`--thin-3D` or `--standard-3D`.

`--thin-3D` - Activates the thin 3D path. (See the 3D modes section below)

`--standard-3D` - Activates the standard 3D path. (See the 3D modes section below)

`--feature-is-index` - If set, the values in `--icol-feature` are interpreted as feature indices. Otherwise, they are expected to be feature names.

`--feature-weights` - Specifies a file to weight each feature. The first column should contain the feature names or indices. Empty lines and lines starting with `#` are skipped.
Negative and non-finite weights are ignored with a warning; zero weights are allowed.

`--default-weight` - Specifies the default weight for features not present in the weights file (only if `--feature-weights` is specified). Default: 0.

`--icol-weight` - 0-based column index for the weight in `--feature-weights`. Default: 1.

`--anchor` - Specifies a file containing fixed anchor points. This is currently
only supported for 2D `slda`. In 3D, fixed anchors are ignored. In `nmf`,
externally loaded anchors are not currently used.

`--sample-list` - Runs the same model and settings on multiple datasets listed in one TSV file. See "Process multiple samples" below.

`--in-memory` - Keeps boundary buffers in memory instead of writing temporary buffer files. If set, `--temp-dir` is not required.

### Algorithm Parameters

`--topic-kernel` defaults to `dense`.
Use `--topic-kernel adaptive` for SLDA with at least 128 factors.
With `--single-molecule` or `--single-feature-pixel`, adaptive decoding automatically uses one-anchor scoring when `--top-k` is 1–16. Ordinary pixels and larger output ranks use full topic scoring.

<!-- `--algo` - Decoding algorithm: `slda` (default) or `nmf`. -->

`--single-feature-pixel` - Enables feature-specific decoding on collapsed pixel/voxel bins. Decoding still uses the user-specified `--pixel-res` / `--pixel-res-z`, but factor probabilities are computed separately for each feature within the same pixel or voxel.

`--single-molecule` - Enables raw single-molecule decoding without collapsing records to pixels or voxels. (This is not recommended for data that do not have single molecule resolution, such as Visium HD)

`--max-iter` - Maximum number of outer iterations. Default: 100.

`--mean-change-tol` - Convergence tolerance for the outer iterations. Default: `1e-3`.

`--background-model` - Background profile file. If provided, background probabilities are modeled explicitly.

`--bg-fraction-prior-a0`, `--bg-fraction-prior-b0` - Beta prior hyperparameters for the background fraction in `slda` mode.

<!-- `--bg-fraction` - Background fraction used by `nmf` mode.

`--model-bin` - Optional binary model used by the EM-NMF MLR path.

`--size-factor` - Size factor used for per-anchor EM updates in `nmf` mode.

`--exact` - Use exact Poisson updates in `nmf` mode.

`--max-iter-inner`, `--tol-inner` - Inner MLE solver controls for `nmf` mode.

`--weight-thres-anchor` - Minimum total weight for an anchor to be kept in `nmf` mode.

`--ridge` - Ridge stabilization parameter for the `nmf` inner solver. -->

### Processing Parameters

`--pixel-res` - Resolution for the analysis, in the same unit as the input coordinates. Default: 1 (each pixel treated independently). Setting the resolution equivalent to 0.5-1μm is recommended, but it could be smaller if your data is very dense. For Visium HD (where the pixel size is 2μm), use `--pixel-res 2`.

`--pixel-res-z` - Resolution for aggregating pixels in the z dimension. Used
only in 3D mode. Default: 1.

`--radius` - Support radius used in pixel-to-anchor weighting. In 2D and thin
3D it also controls the anchor search neighborhood. Default: `anchor-dist *
1.2` in 2D. Adaptive thin 3D requires an explicit radius. Fixed-z thin 3D can
derive a default from the x-y anchor spacing and fixed z-level spacing. In
standard 3D, it does not change the fixed BCC stencil, but it controls the
weight decay scale and contributes to x-y padding.

`--half-life-dist` - Ratio `h` in `(0, 1)` such that an anchor at distance
`h * radius` receives weight `0.5`. Default: `0.7`. The implemented weighting
rule is `w(d) = clamp(1 - (d / radius)^nu, 0.05, 0.95)` with
`nu = log(0.5) / log(h)`.

`--min-init-count` - Minimum accumulated anchor support required for an anchor to be retained during initialization. In thin 3D this support is radius-based and distance-weighted. Default: 10.

`--zmin`, `--zmax` - Optional z filtering range in adaptive thin 3D and
standard 3D. Fixed-z thin 3D requires both values and uses them as its global
anchor bounds.

`--thin-3d-z-levels` - Relative thin-3D anchor positions within the selected z
range. Values must be unique fractions in `[0,1]`.

`--thin-3d-n-z-levels` - Number of evenly spaced thin-3D anchor levels to
generate within the selected z range.

`--thin-3d-fixed-z` - Use the global `zmin`/`zmax` range instead of estimating
the z range separately for every tile or boundary minibatch.

`--thin-3d-z-range-mass` - Fraction of positive raw count mass covered by the
shortest z interval used in adaptive thin 3D. Default: `0.95`.

`--ignore-outside-zrange` - Drop observations outside `[zmin, zmax]` in 3D mode.

`--threads` - Maximum compute threads. Default: 1.

`--max-concurrent-tiles` - Maximum active tiles or boundary jobs. Default: `--threads`.

`--max-ram-gb` - Best-effort RAM target in decimal gigabytes; not a hard limit. Unset by default.

`--profile-scheduler` - Write memory scheduler decisions and allocation snapshots to `<out-pref>.scheduler_profile.tsv`; available for both SLDA and NMF.

`--profile-e-step` - Write per-region SLDA stage timings to `<out-pref>.estep_profile.tsv`. Available for standard pixels without background and either feature-specific mode with or without background; unavailable for NMF.
The `phi_index_probe_ms` column measures the index probe. The `phi_indexed_ms` column measures the index completion, scoring, and normalization for sweeps that use the index. The `phi_update_ms` and `phi_normalize_ms` columns measure scoring and normalization on sweeps with separate passes.

`--seed` - Random seed for reproducibility. If not set or ≤0, a random seed will be generated.

### Output Parameters

`--output-binary` - Writes the main output as `<prefix>.bin` plus `<prefix>.index`. This cannot be combined with `--output-original`.

`--output-original` - Writes the main output as text and includes the original feature names and counts together with the factor results.

`--output-anchors` - Writes anchor-level top-factor assignments to `<prefix>.anchors.tsv`.

`--output-bg-prob-expand` - In text mode, writes one line per feature per pixel to include background probabilities. Ignored if `--output-original` is set.

`--use-ticket-system` - If set, the order of pixels in the output file is deterministic across runs (though not necessarily the same as the input order). It incurs a performance penalty.

`--top-k` - Number of top factors to include in the output. Default: 3.

`--output-coord-digits` - Number of decimal digits to output for coordinates in text mode (used when input coordinates are float or `--output-original` is not set). Default: 2.

`--output-prob-digits` - Number of decimal digits to output for probabilities. Default: 4.

`--ext-col-ints` - Additional integer columns to carry over to the output file. Format: "idx1:name1 idx2:name2 ..." where 'idx' are 0-based column indices. Example: `--ext-col-ints 4:celltype 5:cluster`.

`--ext-col-floats` - Additional float columns to carry over to the output file. Format: "idx1:name1 idx2:name2 ..." where 'idx' are 0-based column indices. Example: `--ext-col-floats 6:quality`.

`--ext-col-strs` - Additional string columns to carry over to the output file. Format: "idx1:name1:len1 idx2:name2:len2 ..." where 'idx' are 0-based column indices and 'len' are maximum lengths of strings. Example: `--ext-col-strs 7:sample_id:20 8:batch:10`.

## 3D data

3D mode needs to be configured explicitly

- Use `--icol-z --thin-3D` for thin 3D (e.g. 10um tissue slice from imaging-based platforms)
- Use `--icol-z --standard-3D` for real, deep 3D
- `--icol-z` without one of those flags is rejected
- 3D mode does not support external fixed anchors
- standard 3D requires positive `--anchor-dist` to define the BCC lattice
- thin 3D and standard 3D both still use the optional `--half-life-dist` for distance-based anchor weighting

### Standard 3D

Standard 3D uses a body-centered cubic (BCC) BCC anchor lattice in the input coordinate system. This is experimental and is only tested on one DeepSTARmap dataset.

Caution: we assume x, y, and z are already use compatible units, see [pts2tiles](pts2tiles.md) for options to scale the input coordinates differently in preprocessing.

- `--anchor-dist` is the preferred way to define the BCC anchor spacing.
- Each pixel is connected to anchors from a fixed local BCC neighborhood:
  the focal BCC cell plus its 14 face-adjacent neighbors.
- `--radius` does not change that fixed neighborhood, but it does control the
  anchor weight decay scale.
- If `--radius` is omitted, it defaults to `1.2 * (2 * anchor-dist / sqrt(3))`.
- Anchor weights are computed from the actual pixel-to-anchor distance and the
  configured support radius.

At the CLI level, standard 3D does not require `--hex-size`,
`--hex-grid-dist`, or `--n-moves`. The required geometry control is
`--anchor-dist`.

If `--zmin` and `--zmax` are provided in standard 3D, they are ignored unless
`--ignore-outside-zrange` is also set.

Example:

```bash
punkst pixel-decode --model ${path}/bcc.model.tsv \
--in-tsv ${path}/transcripts.tiled.tsv --in-index ${path}/transcripts.tiled.index \
--temp-dir ${tmpdir} --out-pref ${out_prefix} --output-binary \
--icol-x 0 --icol-y 1 --icol-z 2 --icol-feature 3 --icol-val 4 \
--standard-3D --anchor-dist 12 \
--pixel-res 0.5 --pixel-res-z 0.5 \
--threads ${threads} --seed 1
```

### Thin 3D

Thin 3D keeps the anchor lattice in x-y and distributes its anchors through a
small local z range. It is designed for thin tissue slices whose z position can
shift slowly across the imaging region.

- One of `--thin-3d-z-levels` or `--thin-3d-n-z-levels` must be provided.
- If both are provided, `--thin-3d-z-levels` takes precedence and
  `--thin-3d-n-z-levels` is ignored with a warning.
- `--thin-3d-z-levels` contains relative fractions in `[0,1]`. When
  `--thin-3d-n-z-levels` is used, centered fractions are generated evenly.
- By default, each tile or boundary minibatch finds the shortest z interval
  containing `--thin-3d-z-range-mass` of its positive raw count mass, then maps
  the relative levels into that interval.
- If one plane alone contains the requested mass, all local levels collapse to
  that plane.
- `--thin-3d-fixed-z` disables adaptation, requires `--zmin/--zmax`, and maps
  the same relative levels into that global range.
- The z coordinate of each anchor is assigned deterministically but
  pseudorandomly from its x-y anchor key, so z levels are mixed across x-y
  without the old periodic stripe pattern.
- Adaptive mode requires `--radius`; it controls both thin-3D anchor
  initialization and the final pixel-to-anchor graph.
- During initialization, each point contributes to every implicit thin-3D
  anchor within the 3D support radius, using the same distance-decay rule that
  is later used during iterative updates.
- The x-y anchor coordinates are still generated from the shifted hex grids.
- Thin-3D anchor retention is therefore radius-based rather than “nearest z
  planes” based.

Example:

```bash
punkst pixel-decode --model ${path}/thin3d.model.tsv \
--in-tsv ${path}/transcripts.tiled.tsv --in-index ${path}/transcripts.tiled.index \
--temp-dir ${tmpdir} --out-pref ${out_prefix} --output-binary \
--icol-x 0 --icol-y 1 --icol-z 2 --icol-feature 3 --icol-val 4 \
--thin-3D --hex-grid-dist 18 --n-moves 3 \
--thin-3d-z-levels 0.15 0.5 0.85 \
--thin-3d-z-range-mass 0.95 --radius 7.5 \
--pixel-res 0.5 --pixel-res-z 1 \
--threads ${threads} --seed 1
```

If you know the data has a fixed z range (perfectly flat), add `--thin-3d-fixed-z` and use `--zmin 0 --zmax 10` to specify the range.

## Process multiple samples

If you want to project the same model onto multiple datasets/samples, you can use `--sample-list` to pass a tsv file containing all samples' information. (In this case, `--in-tsv` and `--in-index` are ignored.)
Note: all other parameters are shared across samples, so the input files should have the same structure.

If your multi-sample data are generated by `punkst multisample-prepare`, it has created a file named `*.persample_file_list.tsv`. You can just pass this file to `--sample-list` and optionally use `--out-pref` to specify an identifier (e.g., the model information) to add to each output file name.

If you created the input file for each sample manually, you can create a tsv file with at least three columns:
sample_id, path to the transcript file created by `pts2tiles`, path to the index file created by `pts2tiles`.

Optional fourth column: output prefix.

Optional fifth column: anchor file path.

If there are headers, all header lines should start with "#".

```bash
punkst pixel-decode --model model.tsv --sample-list multi.persample_file_list.tsv \
--temp-dir /tmp --out-pref results --output-binary \
--icol-x 0 --icol-y 1 --icol-feature 2 --icol-val 3 \
--hex-grid-dist 12 --n-moves 2 --threads 8
```

## Output Files

Files are written with the prefix specified by `--out-pref` (or inferred from `--out`).

### Main output

`<prefix>.bin` - Main pixel-level output in binary format when `--output-binary` is set.

When `--single-feature-pixel` is enabled, each binary record stores integer pixel or voxel coordinates, `featureIdx`, and the top-factor pairs.

When `--single-molecule` is enabled, each binary record stores raw float coordinates, `featureIdx`, and the top-factor pairs.

`<prefix>.tsv` - Main pixel-level output in text format when `--output-binary` is not set.

`<prefix>.index` - Binary index for the main output. This is written for both text and binary modes. In 2D binary mode, the index describes regular square tiles directly.

`<prefix>.anchors.tsv` - Anchor-level top-factor assignments when `--output-anchors` is set.

### Summary statistics:

`<prefix>.pseudobulk.tsv` - Gene-by-factor pseudobulk matrix.

`<prefix>.confusion.tsv` - Factor-by-factor confusion matrix derived from per-pixel assignments.

`<prefix>.denoised_pseudobulk.tsv` - Denoised version of the pseudobulk matrix.

<!-- `nmf` mode does not currently write these three summary files. -->
