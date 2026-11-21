# Reference screening

`punkst reference-screen` compares a target fitted by `topic-model` or
`lda-transform` with feature-by-label pseudobulk references. It reads the
fitted `.model.tsv` and either dense or `--topk-only` `.results.tsv`.

```bash
punkst reference-screen \
  --model target.model.tsv --results target.results.tsv \
  --references /path/to/ref1.pseudobulk.tsv /path/to/ref2.pseudobulk.tsv \
  --reference-ids ref1 ref2 \
  --reference-list /path/to/more_panels.tsv \
  --tau-values 0.8 1.0 --min-shared-features 50 \
  --factor-mass-threshold 0.999 --loading-prune-threshold 1e-6 \
  --min-topk-factor-units 10 \
  --out-prefix screen \
  --threads 12 --verbose 50
```

`--threads` (default `1`) sets the total number of threads to use.

`--verbose v` prints a progress notice after every `v` screened panels and
at completion, including skipped panels. The default `0` disables these
progress notices.

**Reference profiles**

`--reference-list panels.tsv` can replace or supplement `--references`. Each
row must have at least two tab-separated columns: reference ID,
then matrix path. Extra columns are ignored. Lines beginning with `#` are ignored.
For example:

```tsv
#ID    Path
ref1    /path/to/ref1.pseudobulk.tsv
ref2    /path/to/ref2.pseudobulk.tsv
```

`--reference-ids` supplies IDs for `--references` in the same order and must
have exactly the same number of values. Without it, direct references receive
IDs `0`, `1`, `2`, and so on. IDs must be unique across both input options.

Reference matrices have feature names in the first column and nonnegative pseudobulk counts in the remaining columns. Their column headers are used as labels and included in output `Reference` columns.

Panels with malformed matrices, fewer than two label columns, or too few
shared features are skipped with a warning; they contribute no score rows.
If no panel can be scored, the command succeeds and leaves only
`<prefix>.target_factors.tsv`; existing score files at that prefix are removed.

**Filtering**

- `--min-shared-features`

For each reference, all features shared with the target are used.
`--min-shared-features` requires at least that many distinct shared features
before scoring a panel (default `50`; the minimum allowed setting is `2`).

- `--factor-mass-threshold`

To avoid empty or uninformative factors, we first sort target factors by the column sum
of the input matrix and retains the shortest prefix reaching
`--factor-mass-threshold` of total model mass (default `0.999`).
Zero-mass factors are excluded. For dense results, we renormalize each unit's
factor loadings over the retained factors. Units whose retained loadings sum
to `<0.5` are excluded.
The factor inclusion decisions are recorded in `<prefix>.target_factors.tsv`.

For top-k results, all units are used and **recorded probabilities are never
renormalized**. Unlisted loadings are set to zero for this descriptive screen. All model
factors contribute to the moment calculation; model-mass selection determines
only which factors are scored. A selected factor must also appear in at least
`--min-topk-factor-units` units' top-k entries (default `10`) and have positive
recorded abundance. This filter applies only to top-k results.

- `--loading-prune-threshold`

For dense results, normalized unit-level factor loadings at or below
`--loading-prune-threshold` are clipped to zero, then surviving loadings are
renormalized to sum to one. For top-k results, values at or below the threshold
are set to zero without renormalization. Top-k occurrence counts still reflect
the input entries.

**Parameters**

For each factor and threshold in `--tau`, the command fits a symmetric matrix `Q`
with nonnegative entries, total entry mass one, and `trace(Q) >= tau`. It
minimizes the sum of normalized mean and second-moment discrepancies. The
command reports the maximum, 90th, 75th, and 50th percentiles of fitted losses
across retained factors, thus weighting each factor equally.

For top-k results, let $p_i$ contain the printed probabilities for listed
factors and zeros elsewhere, and let $t_i=\sum_k p_{ki}$. With
$z_i=F_rp_i$, factor $k$'s projected target moments are

\[
\mu_{rk}^{\rm obs}=\frac{\sum_i p_{ki}z_i}{\sum_i p_{ki}t_i},\qquad
S_{rk}^{\rm obs}=\frac{\sum_i p_{ki}z_iz_i^\top}{\sum_i p_{ki}t_i^2}.
\]

The denominators calibrate the moments for the recorded mass without
renormalizing any unit's loading vector. The same solver and panel-specific
loss scaling are then used as for dense input. `Rank` sorts by `UpperBound`.
`LowerBound` and `UpperBound` bracket **only the optimized observed-composition
loss** through the convex solver gap. They do not bound compatibility for
possible unlisted loadings. `Gap` and `MaxGap` likewise measure solver
convergence. Top-k scores are descriptive and should be interpreted with the
observed-mass diagnostics, especially for factors with low coverage.
Thresholds are sorted and deduplicated; the default sequence is
`0.5 0.75 1.0`.

Use `--max-iter` (default 300) and `--tol` (default `1e-5`) to control the
solver. Rows with `Status=max_iter` retain valid score bounds but have not met
the requested relative gap tolerance.

**Outputs**

| File | Contents |
| --- | --- |
| `<prefix>.reference_scores.tsv` | One row per reference and threshold, ordered by maximum fitted loss. Contains max, P90, P75, and P50 solver bounds and ranks, feature coverage, worst scored factor, unit counts, and convergence status. |
| `<prefix>.factor_scores.tsv` | Per-scored-factor solver bounds, loss components, fitted trace, and iterations. |
| `<prefix>.target_factors.tsv` | All target factors sorted by model mass, with inclusion flag. In top-k mode, `Abundance` and `EffectiveUnits` use printed probabilities; `TopKUnits` counts appearances. `MeanObservedMass` and `SecondObservedMass` are the factor-weighted means of $t_i$ and $t_i^2$. |

Scores use different gene panels across references, so inspect
`TargetCoverage` when comparing ranks. In top-k mode, `MeanTailMass` and
`MaxTailMass` summarize $\max(0,1-t_i)$ across units after pruning.
