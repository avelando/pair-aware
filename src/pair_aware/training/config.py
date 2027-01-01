from dataclasses import dataclass

from pair_aware.losses import RelationalObjective
from pair_aware.losses.objective import RANKING_OBJECTIVES
from pair_aware.pairing import PAIR_STRATEGIES

STRATEGIES = ("individual", "balanced", *PAIR_STRATEGIES)
PRECISIONS = ("bf16", "fp32")
OPTIONAL_SETTINGS = ("updates", "contrast_set", "selection", "patience")


@dataclass(frozen=True)
class TrainingConfig:
    model: str
    revision: str | None
    max_length: int
    strategy: str
    seed: int
    epochs: int = 5
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    texts_per_batch: int = 16
    eval_texts_per_batch: int = 64
    gradient_accumulation: int = 1
    precision: str = "bf16"
    objective: str = "ce"
    ce_weight: float = 1.0
    relation_weight: float = 1.0
    margin: float = 1.0
    temperature: float = 0.1
    updates: int | None = None
    contrast_set: str | None = None
    selection: str | None = None
    patience: int | None = None

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        if self.strategy not in PAIR_STRATEGIES and self.objective in RANKING_OBJECTIVES:
            raise ValueError(f"The {self.objective} objective requires partners")
        if self.precision not in PRECISIONS:
            raise ValueError(f"Unknown precision: {self.precision}")
        if self.texts_per_batch < 2 or self.texts_per_batch % 2:
            raise ValueError("texts_per_batch must be a positive even number")
        if min(self.epochs, self.gradient_accumulation, self.eval_texts_per_batch) < 1:
            raise ValueError("epochs, accumulation and batch sizes must be positive")
        if self.updates is not None:
            if self.updates < self.epochs or self.updates % self.epochs:
                raise ValueError("updates must be a positive multiple of epochs")
            if self.strategy == "random_dynamic":
                raise ValueError("Random dynamic pairing needs a number of epochs, not of updates")
        if self.selection not in (None, "loss"):
            raise ValueError(f"Unknown selection: {self.selection}")
        if self.selection == "loss" and self.objective in RANKING_OBJECTIVES:
            raise ValueError("Ranking objectives have no validation loss for single texts")
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience must be positive")
        if self.contrast_set is not None and self.objective != "contrastive":
            raise ValueError("contrast_set belongs to the contrastive objective")
        self.build_objective()

    def build_objective(self) -> RelationalObjective:
        return RelationalObjective(
            self.objective,
            self.ce_weight,
            self.relation_weight,
            self.margin,
            self.temperature,
            self.contrast_set or "all",
        )
