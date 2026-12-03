# Run outputs, AEV-PLIG external validation

`comparison.json`   retrained arms: ensemble RMSE, per-seed RMSE, paired
                    bootstrap interval, per-seed Welch test and BH-corrected q
`probe.json`        inference-time probe: for each trained `full` model and for
                    the published 10-model ensemble, the RMSE and the mean
                    absolute prediction change under each intervention
`attribution.json`  occlusion, gradient times input, and integrated gradients
                    with two baselines, per seed, over the full test set
`predictions/`      per-complex predictions, see the README there

`EnsAff_AEVPLIG_sayilar.txt` is the audit trail: every number that appears in
the paper, regenerated from the files above by `paper/aev_numbers.py`.

## Headline

| arm | ensemble RMSE | difference | 95 % interval | q |
|---|---|---|---|---|
| unmodified | 1.4731 | | | |
| protein removed | 1.5261 | +0.0531 | +0.0370, +0.0688 | 0.0054 |
| wrong pocket | 1.5084 | +0.0353 | +0.0207, +0.0507 | 0.0348 |
| ligand identity removed | 1.4403 | -0.0328 | -0.0530, -0.0125 | 0.0368 |
| training labels permuted | 1.6895 | +0.2165 | +0.1832, +0.2505 | 8.8e-07 |

A constant predictor reaches 1.7207 pK on this test set, so the model's entire
learned advantage is 0.2476 pK. The inference-time probe reports 0.5813 pK for
"protein removed" and 1.8385 pK for "ligand identity removed", that is 2.7 and
8.7 times the total the model learned.
