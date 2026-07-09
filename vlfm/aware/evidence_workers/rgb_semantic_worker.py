"""RGB history + BLIP2-ITM semantic verification for Route A TCP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

import numpy as np

from vlfm.aware.rgb_history_buffer import RGBHistoryBuffer


@dataclass
class SemanticEvidence:
    score: float
    frame_scores: List[float]
    consistency: float
    reasons: List[str]


class RGBSemanticWorker:
    """Score detection crops against the target class using BLIP2-ITM."""

    def __init__(
        self,
        itm_client: Any = None,
        *,
        prompt_template: str = "Seems like there is a {target} ahead.",
        min_score_for_support: float = 0.22,
        reject_below: float = 0.12,
    ) -> None:
        self._itm = itm_client
        self._prompt_template = prompt_template
        self._min_support = min_score_for_support
        self._reject_below = reject_below

    def set_itm(self, itm_client: Any) -> None:
        self._itm = itm_client

    def evaluate(
        self,
        buffer: RGBHistoryBuffer,
        target_class: str,
        *,
        max_frames: int = 3,
    ) -> SemanticEvidence:
        reasons: List[str] = []
        if self._itm is None:
            return SemanticEvidence(0.5, [], 0.5, ["itm_unavailable_neutral"])

        crops = buffer.recent_crops(max_frames)
        if not crops:
            return SemanticEvidence(0.0, [], 0.0, ["no_rgb_crops"])

        prompt = self._prompt_template.format(target=target_class.replace("|", "/").split("/")[0].strip())
        scores: List[float] = []
        for crop in crops:
            try:
                score = float(self._itm.cosine(crop, prompt))
                scores.append(score)
            except Exception as exc:
                reasons.append(f"itm_error:{type(exc).__name__}")

        if not scores:
            return SemanticEvidence(0.0, [], 0.0, reasons + ["itm_all_failed"])

        mean_score = float(np.mean(scores))
        if len(scores) >= 2:
            consistency = float(1.0 - min(1.0, np.std(scores) / 0.15))
        else:
            consistency = 0.4

        # Map ITM cosine (~0-1) into evidence score with consistency bonus.
        score = float(np.clip(0.7 * mean_score + 0.3 * mean_score * consistency, 0.0, 1.0))

        if mean_score >= self._min_support:
            reasons.append("semantic_support")
        elif mean_score <= self._reject_below:
            reasons.append("semantic_reject")
        else:
            reasons.append("semantic_uncertain")

        if consistency >= 0.6 and len(scores) >= 2:
            reasons.append("multi_frame_semantic_consistent")
        elif len(scores) >= 2 and consistency < 0.35:
            reasons.append("multi_frame_semantic_unstable")
            score *= 0.7

        return SemanticEvidence(score=score, frame_scores=scores, consistency=consistency, reasons=reasons)
