# Exact but Not Always Transferable: Explaining Linear Cross-Lingual Sentence Retrieval for African Languages

Code, data, split definitions and configurations for the manuscript submitted to
*Mathematical and Computational Applications* (mca-4706094).

## Layout

```
code/
  src/anisomorphism/          implementation: features, alignment (Procrustes, CCA, ridge CCA), CSLS
                              retrieval, exact attribution, post-hoc explainers, statistics
  scripts/                    one entry point per experiment (run_*.py), summaries and figures
  tests/                      unit tests (run by the GitHub workflow)
  requirements.txt            dependencies
  requirements-lock.txt       exact versions behind the reported numbers (numpy < 1.25 is required)
data/
  flores200/                  FLORES-200 dev + devtest, six languages and English (CC BY-SA 4.0)
  ntrex128/                   NTREX-128 newstest2019, six languages and English (CC BY-SA 4.0)
  yoruba_adages/              the Yoruba-English proverb corpus
  splits/                     explicit train/held-out indices (FLORES-200 K = 15, proverbs K = 30)
  diacritic_review_sheets/    the 150 most frequent diacritic variant pairs per language (Yoruba, Igbo),
                              prepared for native-speaker review
results/                      reference JSON files for the main tables
V2_experiment_specifications.md
                              inputs, procedure, statistics and outputs of every analysis
.github/workflows/ci.yml      GitHub Actions workflow: installs the pinned environment, verifies the
                              split definitions and runs the unit tests
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Python 3.11
pip install -r code/requirements-lock.txt pytest
python code/scripts/export_splits.py --check              # the splits match the published ones
python -m pytest code/tests -q                            # unit tests
```

The same steps run on every push, and on demand from the *Actions* tab (`workflow_dispatch`).

## Running the experiments

Each experiment is a script in `code/scripts/`; run it from the repository root, for example

```bash
PYTHONPATH=code/src python code/scripts/run_cca_tuned.py -k 15
PYTHONPATH=code/src python code/scripts/run_xai_ablation.py
```

Output goes to `runs/` (ignored by git). Language names are lower case
(`yoruba isizulu hausa amharic swahili igbo`). The full experiments take hours on a CPU;
`V2_experiment_specifications.md` lists the inputs, settings and outputs of each.

## Licences

Code: MIT (`code/LICENSE`). FLORES-200 and NTREX-128 are redistributed under CC BY-SA 4.0 with their
original licence files. See the manuscript for the proverb corpus.
