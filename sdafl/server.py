"""Server-side execution, Algorithm 2 and Sec. III-I (summary repository)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .filtering import isolation_forest_filter
from .weighting import composite_weight
from .aggregation import weighted_aggregate


@dataclass
class RepositoryEntry:
    summary: np.ndarray
    round_seen: int
    flagged: bool


class SummaryRepository:
    """R^(t) = {(sigma_i^(t_i), tau_i, flag_i)} (Sec. III-I)."""

    def __init__(self, theta: int):
        self.theta = theta
        self.entries: dict[int, RepositoryEntry] = {}

    def update(self, client_id: int, summary: np.ndarray, round_idx: int, flagged: bool) -> None:
        self.entries[client_id] = RepositoryEntry(summary, round_idx, flagged)

    def trusted_history(self, round_idx: int) -> list[np.ndarray]:
        """H^(t) = {i : tau_i >= t - theta and flag_i = 0} (Eq. 17)."""
        return [
            e.summary for e in self.entries.values()
            if e.round_seen >= round_idx - self.theta and not e.flagged
        ]

    def global_distribution(self, round_idx: int, ema_alpha: float | None = None) -> np.ndarray | None:
        history = self.trusted_history(round_idx)
        if not history:
            return None
        if ema_alpha is None:
            return np.mean(history, axis=0)
        g = history[0].copy()
        for sigma in history[1:]:
            g = ema_alpha * g + (1 - ema_alpha) * sigma
        return g


@dataclass
class SDAFLServer:
    """Encapsulates Algorithm 2's hyperparameters, blocklist and repository."""

    n_clients: int
    beta: float = 0.6
    lam: float = 0.3
    theta: int = 8
    t_ban: int = 8
    ema_alpha: float = 0.85
    n_estimators: int = 150
    seed: int = 0
    repository: SummaryRepository = field(init=False)
    blocklist: dict[int, int] = field(default_factory=dict)  # client_id -> round banned
    global_summary: np.ndarray | None = field(default=None, init=False)

    def __post_init__(self):
        self.repository = SummaryRepository(self.theta)

    def _refresh_blocklist(self, round_idx: int) -> None:
        expired = [cid for cid, banned_at in self.blocklist.items() if round_idx - banned_at > self.t_ban]
        for cid in expired:
            del self.blocklist[cid]

    def phase1_filter(self, arriving: dict[int, np.ndarray], round_idx: int, expected_byzantine_frac: float) -> tuple[list[int], list[int]]:
        """Lines 5-19 of Algorithm 2: summary collection, global-distribution update, filtering."""
        self._refresh_blocklist(round_idx)

        # Score EVERY arriving client's summary together, including currently
        # banned ones. Restricting the reference population to only
        # not-yet-banned clients would shrink it every time someone gets
        # flagged, which drifts the "normal" distribution and can snowball
        # into flagging progressively more honest clients each round.
        all_ids = list(arriving.keys())
        summaries = np.stack([arriving[cid] for cid in all_ids])
        flags = isolation_forest_filter(summaries, contamination=expected_byzantine_frac, n_estimators=self.n_estimators, seed=self.seed)

        filtered_ids, admitted_ids = [], []
        for cid, flagged in zip(all_ids, flags):
            self.repository.update(cid, arriving[cid], round_idx, bool(flagged))
            if flagged:
                filtered_ids.append(cid)
                self.blocklist[cid] = round_idx
            elif cid in self.blocklist:
                filtered_ids.append(cid)  # still serving out its ban (Sec. III-F blocklist)
            else:
                admitted_ids.append(cid)

        self.global_summary = self.repository.global_distribution(round_idx, ema_alpha=self.ema_alpha)
        return admitted_ids, filtered_ids

    def phase2_aggregate(
        self,
        global_params: np.ndarray,
        updates: dict[int, np.ndarray],
        deltas: dict[int, int],
        summaries: dict[int, np.ndarray],
    ) -> np.ndarray:
        """Lines 20-32 of Algorithm 2: composite weighting + relevance-weighted aggregation."""
        if not updates or self.global_summary is None:
            return global_params
        ids = list(updates.keys())
        weights = [
            composite_weight(deltas[cid], self.lam, summaries[cid], self.global_summary, self.beta)
            for cid in ids
        ]
        return weighted_aggregate(global_params, [updates[cid] for cid in ids], weights)
