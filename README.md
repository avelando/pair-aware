# Pair-Aware Learning

Experiments comparing training on pairs of texts from opposite classes with conventional text classification.

Work in progress: configurations are being tuned on training and validation data. Official results will be added under `results/official/`. Earlier versions of the project are available as the tags `v1.0.0`, `v2.0.0` and `v3.0.0`; their results are not used here.

## Setup

Requires rootless Podman and, for Transformer runs, an NVIDIA GPU exposed through CDI.

```bash
podman compose build cpu
podman compose run --rm cpu python -m pair_aware.data.prepare --corpus all
podman compose run --rm cpu python -m pair_aware.data.audit --corpus all
podman compose run --rm cpu pytest -q
```

Corpora are downloaded from the pinned sources in `configs/corpora.yaml`, checked by checksum and kept out of the repository.

## Running a campaign

A campaign is one YAML file in `configs/`.

```bash
podman compose run --rm cpu python -m pair_aware.experiments.plan --config configs/pilot.yaml
python3 tools/campaign.py prepare --config configs/pilot.yaml
python3 tools/campaign.py start --config configs/pilot.yaml --mode exploratory --device gpu
python3 tools/campaign.py start --config configs/pilot.yaml --mode exploratory --device cpu
```

`prepare` encodes the training texts and builds the pair tables. `start` detaches the campaign from the terminal. Its container receives only training and validation data. `podman compose` mounts the whole repository and is meant for data preparation, audits and tests, not for exploratory campaigns.

`tools/campaign.py` also has `status`, `pause` (stops after the current run), `resume`, `stop`, `logs`, `failures` and `pending`. After a reboot, use `resume <campaign>`.

## Following progress

```bash
tools/watch.sh
```

Shows every GPU and CPU campaign at the same time, updated each second, with the current run, the remaining time and the expected end. It only reads files and can be closed with Ctrl+C without affecting the experiments. Use `--once` for a single snapshot and `--details` to expand finished campaigns. Estimates come from finished runs of the same campaign with the same corpus and model.

## Modes

Exploratory mode uses training and validation data only and writes to `artifacts/`, which is not versioned. Official mode requires a frozen, committed configuration and a clean Git tree.
