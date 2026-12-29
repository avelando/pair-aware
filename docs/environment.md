# Execution environment

Diagnosed on 2026-12-29.

| Resource | Observed |
|---|---|
| Operating system | Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic |
| CPU | Intel Core i9-14900KF, 24 cores, 32 threads |
| RAM | 61 GiB physical; 32 GiB limit for the whole user account (cgroup `memory.max`) |
| Disk quota | 512 GiB; 19 GiB used at the start |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32,623 MiB, 200 W |
| NVIDIA driver | 595.112.07, CUDA 13.2 |
| Container runtime | Podman 5.7.0 rootless, CDI device `nvidia.com/gpu=0` |

The laboratory manual lists an RTX 5090; this server has an RTX PRO 4500 Blackwell. Timings from earlier versions of this repository came from another machine and are not comparable.

The project container is limited to 24 GiB because the 32 GiB account limit also covers the IDE and the agents.

## GPU use

The laboratory reservation was registered by the user. Every GPU job is preceded by an `nvidia-smi` check for other users' processes. Only one training job runs at a time.

## Container image

`localhost/pair-aware:1.0.0`, 5.72 GB, built from `containers/Containerfile` and `uv.lock`. Verified on the GPU: Python 3.12.12, PyTorch 2.13.0+cu130, CUDA runtime 13.0, Transformers 5.15.0, BF16 supported.

## Benchmark

Measured on 2026-12-29 with 320 training texts, 16 texts per batch, BF16, contrastive objective, AdamW. Every setting gave identical losses and scores when repeated.

| Corpus | Model | Max length | Attention | ms per update | Peak VRAM (GB) | Peak RAM (GB) |
|---|---|---|---|---|---|---|
| puntuguese | BERTimbau base | 128 | eager | 27 | 2.1 | 4.5 |
| puntuguese | BERTimbau base | 128 | SDPA | 25 | 2.1 | 4.5 |
| puntuguese | BERTimbau large | 128 | SDPA | 63 | 6.3 | 8.2 |
| paradetox | BERT base | 128 | SDPA | 25 | 2.1 | 4.1 |
| imdb_cad | BERT base | 512 | eager | 36 | 2.8 | 4.4 |
| imdb_cad | BERT base | 512 | SDPA | 33 | 2.5 | 4.3 |
| fakebr | BERTimbau base | 512 | SDPA | 75 | 4.7 | 4.5 |

These figures underestimate long-text runs: the 320 texts of `imdb_cad` averaged 133 tokens per padded batch, against 370 in the full training set. Measured on random subsets of representative length:

| Corpus | Model | Eager ms per update | SDPA ms per update | SDPA peak VRAM (GB) |
|---|---|---|---|---|
| fakebr | BERTimbau base | 148 | 81 | 4.7 |
| imdb_cad | BERT base | 99 | 65 | 4.3 |
| fakebr | mBERT | 160 | 95 | 5.5 |
| puntuguese | BERTimbau large | 68 | 64 | 6.3 |

BERT models use SDPA. The GPU runs at its 200 W power cap during training.
