# Volleyball Group Activity Recognition

Research code for recognizing individual player actions and team activities in
volleyball videos. The planned model progression is:

```text
Hierarchical temporal models
        ↓
Hierarchical relational networks (GNN)
        ↓
Hypergraph neural networks
```

The current implementation provides the shared annotation, visualization, and
ResNet-50 feature-preprocessing pipeline. The same scripts work with the four
local sample clips and the full dataset on Grex through separate configuration
files.

## Contents

- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Local sample](#local-sample)
- [Full dataset on Grex](#full-dataset-on-grex)
- [Tests](#tests)
- [Resources and acknowledgments](#resources-and-acknowledgments)

## Repository layout

```text
configs/data/              Dataset locations and official splits
scripts/                   Dataset inspection and feature extraction
slurm/                     Grex environment setup and preprocessing jobs
src/volleyball_gar/        Reusable data and backbone code
tests/                     Data-contract tests
```

Raw data is read-only. Generated previews and feature caches are written under
the configured `processed_root`.

## Setup

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

PyTorch builds differ across macOS, CPU-only Linux, and CUDA systems. If the
versions in `requirements.txt` do not suit the machine, install a supported
PyTorch build first and then install the remaining dependencies.

## Local sample

List the four sample clips:

```bash
python scripts/inspect_dataset.py \
    --config configs/data/local_sample.yaml \
    list
```

Save annotated preview frames for one clip:

```bash
python scripts/inspect_dataset.py \
    --config configs/data/local_sample.yaml \
    visualize \
    --video-id 7 \
    --clip-id 38025
```

Add `--show` for interactive display. Previews are saved under
`data/processed/visualizations/`.

Run a one-clip CPU smoke test with random weights:

```bash
python scripts/extract_features.py \
    --config configs/data/local_sample.yaml \
    --max-clips 1 \
    --device cpu \
    --random-weights
```

Then extract pretrained ResNet-50 player-crop features:

```bash
python scripts/extract_features.py \
    --config configs/data/local_sample.yaml \
    --device cpu
```

Use `--image-level` for one whole-frame feature per timestep. Current caches are
skipped by default; pass `--overwrite` to rebuild them intentionally.
Random-weight smoke outputs are kept separate and must not be used as research
features.

The local sample does not include video-level `annotations.txt` files, so its
group labels are reported as `unknown`.

## Full dataset on Grex

From the repository root on Grex, create the Python environment once:

```bash
bash slurm/setup_environment.sh
```

The default Python module is `python/3.11`. To use another available Python 3.11
module:

```bash
export VOLLEYBALL_PYTHON_MODULE=python/3.11.5
bash slurm/setup_environment.sh
```

Inspect the full dataset:

```bash
.venv/bin/python scripts/inspect_dataset.py \
    --config configs/data/grex_full.yaml \
    list \
    --limit 10
```

Submit one clip as a GPU and pretrained-weight smoke test:

```bash
sbatch \
    --array=7%1 \
    slurm/preprocessing/extract_features.sbatch \
    --clip-id 38025
```

After it succeeds, submit the complete 55-video array:

```bash
sbatch slurm/preprocessing/extract_features.sbatch
```

The job is resumable because current caches are skipped. Logs are written to
`slurm/logs/`, and player features are written to
`data/processed/features/resnet50_player/`.

The official split manifest is `configs/data/official_splits.yaml`: 24 training,
15 validation, and 16 test videos. Training and evaluation code must preserve
these video-level boundaries.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Resources and acknowledgments

Dataset:

- [Volleyball dataset, annotations, and format](https://github.com/mostafa-saad/deep-activity-rec)

Related papers:

- [Hierarchical Deep Temporal Models for Group Activity Recognition](https://arxiv.org/pdf/1607.02643)
- [Hierarchical Relational Networks for Group Activity Recognition and Retrieval](https://openaccess.thecvf.com/content_ECCV_2018/papers/Mostafa_Ibrahim_Hierarchical_Relational_Networks_ECCV_2018_paper.pdf)
- [Message Passing Neural Networks for Hypergraphs](https://link.springer.com/chapter/10.1007/978-3-031-15931-2_48)

Large-scale preprocessing, training, and evaluation use the University of
Manitoba's Grex high-performance computing system. This work began during an
Undergraduate Student Research Awards (USRA) research term at the University of
Manitoba.

- [University of Manitoba Grex documentation](https://umanitoba.ca/information-services-technology/research-computing/um-high-performance-computing-system-grex)
- [Digital Research Alliance of Canada: Running jobs](https://docs.alliancecan.ca/wiki/Running_jobs)
