# Sensitivity Is Not Use

Code and analysis for the study *Sensitivity Is Not Use: Testing Whether Structure-Based
Affinity Models Learn from Geometry*.

## What this is

A diagnostic protocol, not a new scoring function. It asks one question of a
structure-based protein-ligand affinity model: does the three-dimensional geometry it is
given actually contribute to the prediction?

The protocol separates two things that are routinely conflated. A model can be
**sensitive** to geometry (perturbing coordinates changes its output) without **using**
it (removing geometry and retraining costs nothing). Only the second is evidence that
geometry carries signal the model has learned to read. Perturbation probes measure the
first and are regularly read as though they measured the second.

Three architectures were tested, each against a retrained control arm rather than against
its own perturbation response.

| Architecture | Parameters | Inference probe says | Retraining from scratch says |
|---|---:|---:|---:|
| Pair representation (axial attention) | 1.962 M | +0.004 pK | -0.013 pK |
| Voxel 3D-CNN | 0.761 M | +1.385 pK | +0.0004 pK |
| E(n)-invariant graph network | 0.431 M | +0.052 pK | -0.0017 pK |
| Contact counts, random forest | - | +0.511 pK | +0.0237 pK |

The contact-count forest is the positive control: a model that provably does use
geometry. It is the only arm where removing geometry and retraining costs anything
significant at both levels (per seed 1.4854 against 1.4618, Welch p = 4e-6). Even there
the inference probe overstates the cost by a factor of 21. For the voxel network the two
measures disagree by three orders of magnitude.

## Three results that came later

**It replicates on an independent corpus.** The whole protocol was rerun from scratch on
HiQBind, which has no PDBbind overlap, on two different sets of structure files (RCSB
downloads processed by this pipeline, and the files HiQBind's authors distribute). The
geometric effect is larger there and the decomposition is different: on PDBbind almost
all of it comes from resolving distance into shells, on HiQBind almost all of it comes
from the 12 A cutoff alone. We tested both explanations we had for that difference and
neither survived, so we report it unexplained rather than picking the corpus that suits
the argument.

**The two model families can be compared on one corpus.** Same complexes, same structure
files, same test set:

| Model | Removing the geometry and refitting costs |
|---|---:|
| Contact counts, random forest | +0.0802 pK, interval +0.0477 to +0.1122 |
| E(n)-invariant graph network | -0.0008 pK, interval -0.0106 to +0.0090 |

The two intervals do not overlap.

**Handing the features over does not transfer the advantage.** Every other experiment
asks a network to build a geometric summary from coordinates *and* to use it, and only
the total is observed. This one separates them by giving a neural learner exactly the 125
contact counts the forest is given, so it has only to use them:

| Learner | 125 features | 25 features | geometry worth |
|---|---:|---:|---:|
| Contact counts, random forest | 1.4606 | 1.4844 | +0.0238 pK |
| Fully connected network, same features | 1.5841 | 1.5349 | -0.0492 pK |

The learner stays 0.1231 pK behind (interval +0.0974 to +0.1479) and gets *better* when
the hundred features carrying the geometry are taken away. On these splits the difficulty
is in using such a summary rather than in building one from coordinates. One neural
family was tested and the claim is bounded accordingly; a fully connected network at this
sample size may also be paying the ordinary price of five times the input dimension, and
these data do not separate the two readings.

## What did not survive its own test

The explanation offered after the first two architectures was architectural: distance
enters additively and nothing forces a contact to be treated as a contact. The third
architecture was built to test that and refutes it. The quantitative account that
replaced it, in which the whole geometric signal is about one seed-to-seed standard
deviation for each network and nine for the forest, makes a prediction, and the
prediction was tested rather than left standing. Pairing the two arms of the equivariant
network with common random numbers cancels 42% of the variance of their difference; the
predicted 0.024 pK is not there. What the measurement does support is between 0.006 and
0.011 pK, a quarter to a half of what the forest extracts from the same distance matrix.

## Reproducing the results

Each notebook runs top to bottom with `Run all` and prints a copy-pasteable report block
at the end. They are cumulative, so the newest one is the one to run:

| Notebook | What it adds | Runtime | Needs |
|---|---|---|---|
| `EnsAff_Colab_v17.ipynb` | the original protocol: three architectures, probes, controls | ~6 h | GPU |
| `EnsAff_Colab_v19.ipynb` | paired training with common random numbers | ~6 h | GPU |
| `EnsAff_Colab_v20.ipynb` | HiQBind shell ladder, RCSB path | ~3 h | GPU |
| `EnsAff_Colab_v22.ipynb` | the subsample control, eleven draws | ~2 h | GPU |
| `EnsAff_Colab_v23.ipynb` | HiQBind archive path, the handoff test, the equivariant network on HiQBind | ~5 h | GPU, High-RAM for the archive section |

High-RAM is needed only in the v23 section that indexes the 8 GB HiQBind archive;
everything else runs in a standard GPU runtime. The chain cache in `ensaff/ccdyn.py` is
capped at 1500 parsed chains for exactly this reason.

To run the package directly instead:

```bash
pip install -r requirements.txt
pip install -e .
python -m ensaff.train --help
```

## Data

All data are public and need no registration, licence or account. Affinity labels and
splits come from the Leak Proof PDBBind release (CL1 non-covalent: 7393 train, 1370
validation, 4250 test, of which 4222 test complexes are scored in the paired
comparisons). The independent corpus is HiQBind, released by its authors under CC BY 4.0;
both its metadata table and its prepared structure archive are used, and the indexing
code for each is in `ensaff/hiqbind.py`. Complex structures are otherwise downloaded by
identifier from the RCSB Protein Data Bank; the retrieval and validation code is in
`ensaff/fetch_structures.py` and `tools/validate_extraction.py`. Structure files are not
redistributed here.

## Layout

```
ensaff/      the pipeline
  data.py              splits, labels, leak-proof split handling
  features.py          featurisation
  embed.py             protein representations
  model.py             pair-representation model (axial attention)
  voxel.py             voxel 3D-CNN, second architecture
  equiv.py             E(n)-invariant graph network, third architecture
  contactcount.py      contact-count features
  ccdyn.py             shell ladder, sibling conformations, RMSF, paired bootstrap
  conformers.py        sibling-crystal ensembles by Kabsch superposition
  geom_probe.py        inference-time perturbation probes
  ablate_states.py     retrained control arms
  baseline.py          ligand-fingerprint baseline
  paired.py            paired training with common random numbers, SWA, power analysis
  hiqbind.py           HiQBind loader, archive indexing, PDBbind-overlap check
  hq_shells.py         the shell ladder driver on HiQBind
  handoff.py           the discrimination test: can a network use handed features
  train.py             training, evaluation, pose discrimination
  ensemble.py          multi-seed ensembling
  compare.py           paired bootstrap and per-seed Welch tests
  evaluate.py          metrics
  applicability.py     applicability domain
  fetch_structures.py  RCSB retrieval
  report.py            the report block the notebook prints

tools/       tests and validation
  test_voxel.py             grid framing, mass conservation
  test_ccdyn.py             shell ladder, zero-shell collapse to the outer product
  test_equiv.py             translation and rotation invariance to ~1e-8
  test_paired.py            pairing really pairs; both report bugs have regression tests
  test_hiqbind.py           loader, overlap check, archive indexing on a mock layout
  test_handoff.py           the handoff experiment is fair, not that it came out a
                            particular way: selection on validation, scaler fitted on
                            train only, both learners on the same complexes
  sync_notebooks.py         notebooks embed copies of the modules; --check fails if a
                            copy is stale, --preflight fails if a cell calls something
                            no earlier cell prepared
  validate_voxel_probe.py   probe sanity on the voxel grid
  validate_extraction.py    structure retrieval correctness
  make_public.py            strips the confidentiality banners this repository carried
                            before it was opened; already run, kept as a record

paper/       figure and manuscript checks
  figstyle.py   shared style and the DATA block; every number carries a comment
                naming the table it came from, and nothing is recomputed here
  figures.py    the 13 figures and the TOC graphic
  check.py      structural checks on the manuscript and its supporting information,
                read together so that a cross-document reference cannot dangle
  numcheck.py   fails if an edit introduces a number that was not there before; reads
                both documents, so moving a number into the supporting information is
                not counted as losing it
  multiplicity.py  Benjamini-Hochberg correction inside prespecified families
  refs.py       the reference list, each entry checked against OpenAlex or arXiv
  refs_style.py converts those entries to Vancouver and verifies that the conversion
                kept every author, year, identifier and page number
```

## Statistical protocol

Every comparison is paired on the same test complexes and reported two ways: a paired
bootstrap over complexes (2000 resamples, 95% percentile interval) and a per-seed Welch
t-test over independently seeded runs. An effect is called real only when both levels
agree. Where they disagree, the paper says so and does not claim the effect. The per-seed
tests are corrected for multiplicity with Benjamini-Hochberg inside prespecified
families; the correction changes no conclusion, and the one result that is sensitive to
how the families are drawn is identified as such.

Pose-discrimination chance level is computed from the states actually used at evaluation
as `1 / C(n_real + n_decoy, n_real)`, in `train.py:_chance_level`. An earlier version
printed a chance level derived from the wrong decoy count. That defect and ten others
found by an adversarial audit are recorded in the Supporting Information of the paper,
together with three retractions of claims the experiments did not support, two defects
that were in the instrument built to test our own account, and one intervention that made
the model worse and is reported because the opposite outcome would have been reported.

## Citation

See `CITATION.cff`.

## Licence

MIT, see `LICENSE`. The licence covers the code in this repository. It does not cover the
manuscript text or figures.

## Generative AI declaration

Claude (Anthropic) was used to write this pipeline, to propose and specify the
perturbation probes and the retrained control arms, to perform the statistical analysis
of the logged outputs, and to draft the manuscript. The same assistant conducted an
adversarial audit of its own code, which is how most of the defects recorded in the
Supporting Information were found. All training and evaluation runs were executed by the
author. The author takes full responsibility for the content.
