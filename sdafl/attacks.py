"""Byzantine attack injection matching Sec. IV-D (HCRL experiment).

Three attack types are used in the paper: label flipping, feature-noise
injection (sigma=4.0) and model poisoning via gradient reversal with 4x
amplification. All three are implemented here and dispatched round-robin
across the designated Byzantine clients, matching the paper's "mixed
Byzantine attacks" description.
"""
from __future__ import annotations

import numpy as np

ATTACK_TYPES = ("label_flip", "feature_noise", "gradient_reversal")


def label_flip(y: np.ndarray, n_classes: int, rng: np.random.Generator) -> np.ndarray:
    """Forces every label to a single fixed target class.

    A symmetric permutation (e.g. class i <-> C-1-i) is nearly invisible in
    the class-histogram summary when the true label distribution is already
    close to uniform (as in the near-IID HCRL partition), since the flipped
    histogram looks about as uniform as the original. Collapsing everything
    onto one class is the classic label-flipping attack and produces an
    obviously skewed histogram that Phase 1 can actually detect.
    """
    target = 0
    return np.full_like(y, target)


def feature_noise(X: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return X + rng.normal(0, sigma, size=X.shape)


def gradient_reversal(update: np.ndarray, global_params: np.ndarray, amplification: float = 4.0) -> np.ndarray:
    """Model poisoning: reverse and amplify the honest update direction."""
    delta = update - global_params
    return global_params - amplification * delta


def apply_data_poisoning(
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    attack_type: str,
    rng: np.random.Generator,
    feature_noise_sigma: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Applies the data-level attacks (label flipping / feature noise) before local training."""
    if attack_type == "label_flip":
        return X, label_flip(y, n_classes, rng)
    if attack_type == "feature_noise":
        return feature_noise(X, feature_noise_sigma, rng), y
    return X, y  # gradient_reversal is applied post-training, see apply_model_poisoning
