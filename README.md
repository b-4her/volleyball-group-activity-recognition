# Volleyball Group Activity Recognition

Research code for recognizing individual player actions and team-level
activities in volleyball videos. The planned progression is:

```text
Hierarchical temporal models
        ↓
Hierarchical relational networks (GNN)
        ↓
Hypergraph neural networks
```

The current implementation focuses only on the shared data and feature
preprocessing path. The same Python entry points run on the four local sample
clips and the full dataset on Grex; configuration selects the data location.

## Repository layout

```text
configs/data/              Local and Grex dataset locations
scripts/                   Lightweight executable entry points
slurm/preprocessing/       Grex feature-preparation jobs
src/volleyball_gar/data/   Annotation, discovery, visualization, and caching
src/volleyball_gar/backbones/
                           Shared image feature extractors
tests/                     Focused data-contract tests
```

Raw data is read-only. Generated previews and feature caches are written under
the configured `processed_root`.

## Dataset source

The Volleyball dataset, annotations, download links, and data-format details can
be found in the authors' original repository:

- [mostafa-saad/deep-activity-rec](https://github.com/mostafa-saad/deep-activity-rec)

## Dataset splits

The official video-level train, validation, and test assignments are stored in
`configs/data/official_splits.yaml`. The split contains 24 training videos,
15 validation videos, and 16 test videos. Every source video from `0` through
`54` belongs to exactly one split.

Feature preprocessing may run over all three splits because the current
ImageNet backbone is frozen. Future training, validation, model selection, and
evaluation code must use this manifest to preserve the official boundaries.

## Installation

The repository does not need to be installed as a Python package. Executable
scripts load reusable code directly from `src/`.

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

PyTorch installation differs across macOS, CPU-only Linux, and CUDA-enabled
Grex environments. If the PyTorch packages in `requirements.txt` are not
appropriate for a machine, install its supported PyTorch build first and then
install the remaining requirements.

## Inspect the local sample

List the four sample clips and their retained temporal sizes:

```bash
python scripts/inspect_dataset.py \
    --config configs/data/local_sample.yaml \
    list
```

Each clip retains 10 frames: five before the labeled target frame, the target
frame itself, and four after it.

Write annotated preview frames:

```bash
python scripts/inspect_dataset.py \
    --config configs/data/local_sample.yaml \
    visualize \
    --video-id 7 \
    --clip-id 38025
```

Display the annotated frames interactively while also saving them:

```bash
python scripts/inspect_dataset.py \
    --config configs/data/local_sample.yaml \
    visualize \
    --video-id 7 \
    --clip-id 38025 \
    --show
```

Use `--wait-ms` to control how long each frame remains visible. For example,
the following displays each frame for 500 milliseconds:

```bash
python scripts/inspect_dataset.py \
    --config configs/data/local_sample.yaml \
    visualize \
    --video-id 7 \
    --clip-id 38025 \
    --show \
    --wait-ms 500
```

Saved previews are written under
`data/processed/visualizations/<video_id>/<clip_id>/`. On macOS, open the
example output directory with:

```bash
open data/processed/visualizations/7/38025/
```

Interactive display requires a local graphical session and should not be used
inside a Grex batch job.

The local sample currently lacks video-level `annotations.txt` files, so its
group labels are reported as `unknown`. Copy the authoritative metadata for
these four clips before using the sample for group-activity training.

## Extract local sample features

First, run a one-clip execution smoke test on CPU:

```bash
python scripts/extract_features.py \
    --config configs/data/local_sample.yaml \
    --max-clips 1 \
    --device cpu \
    --random-weights
```

Random-weight smoke outputs are isolated under
`data/processed/features/resnet50_random_player/` and must not be used as
research features.

Then extract pretrained ResNet-50 player-crop features for all four clips:

```bash
python scripts/extract_features.py \
    --config configs/data/local_sample.yaml \
    --device cpu
```

Use `--image-level` for one whole-frame feature per timestep. Existing outputs
with the same temporal-window schema are skipped by default. Caches from an
older frame-window configuration are rebuilt automatically; pass `--overwrite`
only when intentionally rebuilding an otherwise current cache.

Each compressed NumPy output contains features, frame IDs, player IDs, boxes,
individual action labels, tracking flags, the optional group label, source
paths, and preprocessing metadata.

Prepared player features are written to:

```text
data/processed/features/resnet50_player/<video_id>/<clip_id>.npz
```

## Run the same pipeline on Grex

The Grex checkout is expected at:

```text
~/projects/def-cjhuofw-ab/b4her/volleyball-group-activity-recognition
```

Its full dataset configuration uses repository-relative paths:

```text
data/raw/videos
data/raw/volleyball_tracking_annotation
data/processed
```

No data or output environment variables are required. Start from the repository
root:

```bash
cd ~/projects/def-cjhuofw-ab/b4her/volleyball-group-activity-recognition
```

Create the Grex Python environment once:

```bash
bash slurm/setup_environment.sh
```

The setup script loads `python/3.11`, creates an ignored `.venv` inside the
repository, installs the pinned PyTorch and Torchvision pair with CUDA 12.6
support, installs the remaining requirements, and verifies all imports. If Grex
provides a different Python 3.11 module name, find it with
`module spider python` and override the default:

```bash
export VOLLEYBALL_PYTHON_MODULE=python/3.11.5
bash slurm/setup_environment.sh
```

Activate the environment for interactive inspection commands:

```bash
module load python/3.11
source .venv/bin/activate
```

If `VOLLEYBALL_PYTHON_MODULE` was overridden during setup, load that same module
interactively and keep the variable exported when submitting Slurm jobs.

Inspect the full dataset:

```bash
python scripts/inspect_dataset.py \
    --config configs/data/grex_full.yaml \
    list \
    --limit 10
```

Extract full-dataset features:

```bash
python scripts/extract_features.py \
    --config configs/data/grex_full.yaml \
    --device cuda
```

Only paths, workload size, and compute resources change between local and Grex
runs. Parsing, temporal windowing, preprocessing, and output schemas remain the
same.

## Grex Slurm preprocessing

The feature-preparation job is a Slurm array with one task per source video.
At most ten videos run concurrently, and current feature caches are skipped so
the job can be resumed safely. Outdated temporal-window caches are rebuilt.

Submit jobs from the repository root. The job loads `python/3.11` and uses
`.venv/bin/python` automatically, so an interactive environment does not need
to remain activated. Before preprocessing begins, the job verifies that
PyTorch can execute on its assigned GPU and supports the GPU's compute
capability.

First submit one clip as a GPU and pretrained-weight smoke test:

```bash
sbatch \
    --array=7%1 \
    slurm/preprocessing/extract_features.sbatch \
    --clip-id 38025
```

After that job succeeds, submit the complete 55-video array:

```bash
sbatch slurm/preprocessing/extract_features.sbatch
```

If Grex requires an explicit account for your user, supply it at submission:

```bash
sbatch --account=def-your-pi slurm/preprocessing/extract_features.sbatch
```

The script defaults to the general `gpu` partition. A different accessible GPU
partition can be selected through `sbatch --partition=...`. Do not add a QOS;
Grex rejects user-specified QOS values.

Slurm logs are written under `slurm/logs/`. Prepared features are written under
`data/processed/features/resnet50_player/`.

## Tests

The current data-contract tests use the Python standard library:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Research computing

Large-scale preprocessing, training, and evaluation for this project were
carried out on the University of Manitoba's Grex high-performance computing
system during my work as an Undergraduate Student Research Awards (USRA)
student researcher at the University of Manitoba.

This repository uses Slurm to submit batch and array jobs to Grex. The workflow
is similar to the Slurm-based job-submission workflow used on Digital Research
Alliance of Canada systems, although available partitions, accounts, and
hardware may differ between clusters.

Resources:

- [University of Manitoba Grex documentation](https://umanitoba.ca/information-services-technology/research-computing/um-high-performance-computing-system-grex)
- [Digital Research Alliance of Canada: Running jobs](https://docs.alliancecan.ca/wiki/Running_jobs)

## Papers

- [Hierarchical Deep Temporal Models for Group Activity Recognition](https://arxiv.org/pdf/1607.02643)
- [Hierarchical Relational Networks for Group Activity Recognition and Retrieval](https://openaccess.thecvf.com/content_ECCV_2018/papers/Mostafa_Ibrahim_Hierarchical_Relational_Networks_ECCV_2018_paper.pdf)
