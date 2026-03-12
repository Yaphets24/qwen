"""
Target file: vllm_ascend/sample/sampler.py
Type: modify existing file
Status: pseudocode / design skeleton
"""

from __future__ import annotations

import torch

from vllm.v1.sample.sampler import Sampler


class AscendSampler(Sampler):
    def __init__(self, logprobs_mode='raw_logprobs', rep_penalty_state=None):
        super().__init__(logprobs_mode=logprobs_mode)
        self.rep_penalty_state = rep_penalty_state
        self.batch_state_idx: torch.Tensor | None = None
        self.rep_fastpath_enabled = False
        self._predict_bonus_token = False
        # keep the existing Ascend top-k/top-p setup here ...

    def set_repetition_context(
        self,
        batch_state_idx: torch.Tensor | None,
        rep_fastpath_enabled: bool,
    ) -> None:
        self.batch_state_idx = batch_state_idx
        self.rep_fastpath_enabled = rep_fastpath_enabled

    def apply_logits_processors(
        self,
        logits: torch.Tensor,
        sampling_metadata,
        predict_bonus_token: bool,
    ) -> torch.Tensor:
        self._predict_bonus_token = predict_bonus_token
        try:
            # Reuse upstream ordering for:
            #   1) allowed_token_ids
            #   2) bad_words
            #   3) non-argmax-invariant logits processors
            #   4) penalties
            return super().apply_logits_processors(
                logits,
                sampling_metadata,
                predict_bonus_token,
            )
        finally:
            self._predict_bonus_token = False

    def apply_penalties(
        self,
        logits: torch.Tensor,
        sampling_metadata,
        output_token_ids: list[list[int]],
    ) -> torch.Tensor:
        if sampling_metadata.no_penalties:
            return logits

        if (
            not self.rep_fastpath_enabled
            or self.rep_penalty_state is None
            or self.batch_state_idx is None
            or self._predict_bonus_token
        ):
            return super().apply_penalties(logits, sampling_metadata, output_token_ids)

        self.rep_penalty_state.apply_repetition_penalty(
            logits=logits,
            batch_state_idx=self.batch_state_idx,
            repetition_penalties=sampling_metadata.repetition_penalties,
        )
        return logits
