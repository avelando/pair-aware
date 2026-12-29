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
podman compose run --rm gpu python -m pair_aware.experiments.prepare_similarity --config configs/pilot.yaml
podman compose run --rm gpu python -m pair_aware.experiments.run --config configs/pilot.yaml --mode exploratory
```

Exploratory mode uses training and validation data only and writes to `artifacts/`, which is not versioned. Official mode requires a frozen, committed configuration and a clean Git tree.
