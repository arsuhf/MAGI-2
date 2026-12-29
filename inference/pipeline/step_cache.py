"""Denoising steps that do not run the transformer: their velocity is predicted from the last two that did.

In the middle of the 16 steps the velocity differs from the one before by 4 to 7 %, at both ends by 15 to 40 %, so only
steps from the middle are skipped. This is an approximation: it changes the clips slightly.
"""

from __future__ import annotations

from typing import Optional

import torch

from inference.common.magi2_config import StepCacheConfig

Velocity = tuple[torch.Tensor, torch.Tensor]


class StepCache:
    """The (video, audio) velocities of the last two steps of one clip that ran."""

    def __init__(self, config: Optional[StepCacheConfig]) -> None:
        self.config = config
        self.kept: list[Velocity] = []

    def predict(self, step: int) -> Optional[Velocity]:
        """The velocities of ``step`` (from 0) if it is one to skip, else None: it has to run. ``v1 + a (v1 - v2)`` of
        the last two velocities, with the step's own ``a`` for the video and for the audio."""
        if self.config is None or step not in self.config.steps or not self.kept:
            return None
        k, new = self.config.steps.index(step), self.kept[-1]
        if len(self.kept) == 1:
            return new
        ahead = self.config.video_ahead[k], self.config.audio_ahead[k]
        return tuple(n + a * (n - o) for n, o, a in zip(new, self.kept[-2], ahead))

    def keep(self, velocity: Velocity) -> None:
        if self.config is not None:
            self.kept = [*self.kept[-1:], velocity]
