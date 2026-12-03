# Per-complex test predictions

One file per arm and seed. Each `.npz` holds three arrays of length 4185 over
the common test set: `pred` (prediction, pK), `true` (measured affinity, pK) and
`pid` (PDB identifier). The paired `.json` holds that run's metadata: validation
RMSE, best epoch, test RMSE and wall time.

Every number in the paper can be recomputed from these files with
`paper/aev_numbers.py`.

## Present here

```
full_s0..s4        unmodified model
far_s0..s4         protein removed (AEV block exactly zero)
mismatch_s0..s4    ligand placed in another complex's pocket
```

## To be added from the run archive

```
ligzero_s0..s4     ligand descriptors zeroed, AEV block kept (positive control)
yshuffle_s0..s4    training labels permuted (positive control)
```

These ten files are in `EnsAff_aevx_runs.zip` produced by the final cell of
`notebooks/EnsAff_Colab_v29.ipynb`. Copy `ligzero_s*_test.npz`,
`ligzero_s*.json`, `yshuffle_s*_test.npz` and `yshuffle_s*.json` into this
directory. The headline numbers for both arms are already in
`../comparison.json` and `../probe.json`, so the paper is reproducible without
them; the per-complex files are needed only to redraw per-complex figures.

## Not in this repository

The 25 trained checkpoints (`*.pt`, about 30 MB each, 750 MB in total) are too
large for version control. They are archived with the run and can be released on
Zenodo if a reviewer asks.
