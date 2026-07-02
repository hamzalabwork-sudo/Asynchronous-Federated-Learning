"""Client-side execution, Algorithm 1."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .attacks import apply_data_poisoning
from .model import SoftmaxClassifier
from .summaries import generate_summary


@dataclass
class Client:
    client_id: int
    X: np.ndarray
    y: np.ndarray
    n_classes: int
    delay: int = 1  # relative local-computation time; 1 = fastest, 6 = 6x straggler (Stafford Device 2)
    is_byzantine: bool = False
    attack_type: str | None = None  # "label_flip" | "feature_noise" | "gradient_reversal"
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    @property
    def n_samples(self) -> int:
        return len(self.X)

    def training_data(self) -> tuple[np.ndarray, np.ndarray]:
        """Applies data-level poisoning attacks (label flip / feature noise) if configured."""
        if self.is_byzantine and self.attack_type in ("label_flip", "feature_noise"):
            return apply_data_poisoning(self.X, self.y, self.n_classes, self.attack_type, self.rng)
        return self.X, self.y

    def compute_summary(self) -> np.ndarray:
        """Phase 1: sigma_i^(t) = pi_gen(D_i) (line 3, Algorithm 1)."""
        X, y = self.training_data()
        return generate_summary(X, y, self.n_classes)

    def local_train(
        self,
        global_params: np.ndarray,
        n_features: int,
        epochs: int = 1,
        lr: float = 0.05,
        batch_size: int = 64,
        l2: float = 0.001,
        clip_norm: float = 5.0,
        momentum: float = 0.9,
    ) -> np.ndarray:
        """Phase 2: local SGD from the received global model (lines 11-16, Algorithm 1)."""
        model = SoftmaxClassifier(n_features, self.n_classes, seed=self.client_id)
        model.set_params(global_params.copy())
        X, y = self.training_data()
        seed = int(self.rng.integers(0, 2**31 - 1))
        updated = model.local_train(
            X, y, epochs=epochs, lr=lr, batch_size=batch_size,
            l2=l2, clip_norm=clip_norm, momentum=momentum, seed=seed,
        )
        if self.is_byzantine and self.attack_type == "gradient_reversal":
            from .attacks import gradient_reversal
            updated = gradient_reversal(updated, global_params, amplification=4.0)
        return updated
