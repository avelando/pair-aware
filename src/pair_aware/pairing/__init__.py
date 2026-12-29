from pair_aware.pairing.embeddings import (
    DEFAULT_ENCODER,
    DEFAULT_ENCODER_REVISION,
    compute_similarity,
)
from pair_aware.pairing.fraction import select_fraction
from pair_aware.pairing.tables import (
    PAIR_STRATEGIES,
    build_pairs,
    similarity_diagnostics,
    split_by_label,
)

__all__ = [
    "DEFAULT_ENCODER",
    "DEFAULT_ENCODER_REVISION",
    "PAIR_STRATEGIES",
    "build_pairs",
    "compute_similarity",
    "select_fraction",
    "similarity_diagnostics",
    "split_by_label",
]
