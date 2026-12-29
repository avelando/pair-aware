# Execution environment

Diagnosed on the server on 2026-12-29 with unprivileged commands.

## Server

| Resource | Total |
|---|---|
| Operating system | Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic, x86_64 |
| CPU | Intel Core i9-14900KF, 24 physical cores, 32 threads |
| RAM | 61 GiB, 8 GiB swap |
| Disk | 1.8 TB NVMe, 1.5 TB free |
| GPU | one NVIDIA RTX PRO 4500 Blackwell, 32,623 MiB, power limit 200 W |
| NVIDIA driver | 595.112.07, supports CUDA up to 13.2 |
| Container runtime | Podman 5.7.0 rootless, crun, cgroups v2, CDI device `nvidia.com/gpu=0` |

The laboratory manual lists an RTX 5090; the installed card is the one above.

## Available to this project

| Resource | Limit |
|---|---|
| RAM | 32 GiB for the whole user account (cgroup `memory.max`), including the IDE and the agents |
| Disk | 512 GiB quota, 36 GiB used at the diagnosis |
| CPU | no quota; the project uses at most 16 threads in total |
| GPU | shared; reserved by the user, checked for other processes before every run |

Container memory limits: GPU campaign 14 GiB, CPU campaign 10 GiB, progress interface 1 GiB. The sum, 25 GiB, leaves 7 GiB of the account limit for the IDE and the agents.

User lingering is enabled, so detached containers survive the end of every session. They do not restart by themselves after a reboot; the campaign is then resumed with one command.

## Container

`localhost/pair-aware:1.1.0`, 5.81 GB, Debian 12, built from `containers/Containerfile` (base image pinned by digest) and `uv.lock` (every package pinned with hashes).

| Package | Version | Package | Version |
|---|---|---|---|
| Python | 3.12.12 | transformers | 5.15.0 |
| PyTorch | 2.13.0+cu130 | tokenizers | 0.22.2 |
| CUDA runtime | 13.0 | scikit-learn | 1.9.0 |
| cuDNN | 9.20.0 | scipy | 1.17.0 |
| numpy | 2.5.3 | pandas | 2.3.2 |
| nltk | 3.10.4 | threadpoolctl | 3.8.0 |
| sentencepiece | 0.2.3 | protobuf | 7.37.1 |
| PyYAML | 6.0.5 | tqdm | 4.70.2 |
| pytest | 9.2.0 | ruff, mypy | 0.17.8, 2.5.0 |

Verified in this image: CUDA computation, BF16 support, 33.7 GB visible on the GPU.

## Deterministic settings

`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, seeded Python, NumPy and PyTorch generators, SDPA attention for BERT models.

## Benchmark

Measured by the pilot on 2026-12-29 (seed 7, one epoch, batches of 16 texts, BF16), with the GPU and CPU campaigns running at the same time. Times include loading and validation.

| Corpus | Model | Updates per epoch | Total time, one epoch (s) | Training, one epoch (s) | GPU memory (GiB) | RAM (GiB) |
|---|---|---:|---:|---:|---:|---:|
| `puntuguese` | BERTimbau base | 248 | 7.8 | 6.4 | 2.1 | 3.3 |
| `puntuguese` | BERTimbau large | 248 | 19.2 | 16.3 | 6.3 | 6.2 |
| `puntuguese` | mBERT | 248 | 10.0 | 8.4 | 3.4 | 4.2 |
| `fakebr` | BERTimbau base | 317 | 33.0 | 27.3 | 4.7 | 3.5 |
| `fakebr` | BERTimbau large | 317 | 102.0 | 86.9 | 12.6 | 5.8 |
| `fakebr` | mBERT | 317 | 38.5 | 31.9 | 5.4 | 4.4 |
| `imdb_cad` | BERT base | 213 | 18.9 | 14.9 | 4.6 | 3.7 |
| `imdb_cad` | mBERT | 213 | 22.3 | 18.0 | 5.4 | 4.2 |
| `paradetox` | BERT base | 1,031 | 27.8 | 25.8 | 2.1 | 3.4 |
| `paradetox` | mBERT | 1,031 | 37.5 | 35.2 | 3.4 | 4.3 |

Traditional models take 0.3 to 9.3 s, except those with the RBF SVM: the SVM and the ensemble take about 4 s on `puntuguese`, 31 s on `imdb_cad`, 59 s on `paradetox` and 80 s on `fakebr`. They use at most 1.5 GiB.

Preparation of the pilot (28,922 texts encoded and 101 pair tables) took 3 min 42 s.

GPU campaigns run one training at a time. Two simultaneous trainings were not evaluated.
