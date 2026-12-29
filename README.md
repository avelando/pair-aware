# Pair-Aware Learning

Experiments comparing training on pairs of texts from opposite classes with conventional text classification.

Work in progress. Results published by earlier versions of this repository were removed from the tree; they remain in the Git history and are not used here.

- [Steps](docs/steps.md)
- [Protocol](docs/protocol.md)
- [Architecture](docs/architecture.md)
- [Environment](docs/environment.md)

## Setup

```bash
podman compose build cpu
podman compose run --rm cpu pytest -q
```
