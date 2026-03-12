"""
Target file: vllm_ascend/sample/rejection_sampler.py
Type: new file
Status: pseudocode / design skeleton
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from vllm.v1.sample.rejection_sampler import RejectionSampler


class AscendRejectionSampler(RejectionSampler):
    def __init__(self, sampler, rep_penalty_state):
        super().__init__(sampler)
        self.rep_penalty_state = rep_penalty_state
        self.batch_state_idx: torch.Tensor | None = None
        self.rep_fastpath_enabled = False

    def set_repetition_context(
        self,
        batch_state_idx: torch.Tensor | None,
        rep_fastpath_enabled: bool,
    ) -> None:
        self.batch_state_idx = batch_state_idx
        self.rep_fastpath_enabled = rep_fastpath_enabled

    @staticmethod
    def _build_expanded_local_pos(num_draft_tokens: list[int], device: torch.device) -> torch.Tensor:
        if not num_draft_tokens or sum(num_draft_tokens) == 0:
            return torch.empty((0,), dtype=torch.int32, device=device)
        parts = [
            torch.arange(n, dtype=torch.int32, device=device)
            for n in num_draft_tokens
            if n > 0
        ]
        return torch.cat(parts, dim=0) if parts else torch.empty((0,), dtype=torch.int32, device=device)

    @staticmethod
    def _flatten_spec_token_ids(spec_token_ids: list[list[int]], num_draft_tokens: list[int], device: torch.device) -> torch.Tensor:
        flat: list[int] = []
        for draft_ids, n in zip(spec_token_ids, num_draft_tokens):
            if n <= 0:
                continue
            flat.extend(draft_ids[:n])
        return torch.tensor(flat, dtype=torch.int32, device=device)

    def apply_penalties(
        self,
        logits: torch.Tensor,
        sampling_metadata,
        metadata,
        repeat_indices: torch.Tensor,
        output_token_ids: list[list[int]],
    ) -> torch.Tensor:
        if sampling_metadata.no_penalties:
            return logits

        if (
            not self.rep_fastpath_enabled
            or self.batch_state_idx is None
            or self.rep_penalty_state is None
        ):
            return super().apply_penalties(
                logits,
                sampling_metadata,
                metadata,
                repeat_indices,
                output_token_ids,
            )

        expanded_state_idx = self.batch_state_idx[repeat_indices]
        expanded_local_pos = self._build_expanded_local_pos(metadata.num_draft_tokens, logits.device)
        flat_draft_token_ids = self._flatten_spec_token_ids(
            sampling_metadata.spec_token_ids,
            metadata.num_draft_tokens,
            logits.device,
        )
        rep = sampling_metadata.repetition_penalties[repeat_indices]

        self.rep_penalty_state.apply_repetition_penalty_spec(
            logits=logits,
            expanded_state_idx=expanded_state_idx,
            expanded_local_pos=expanded_local_pos,
            flat_draft_token_ids=flat_draft_token_ids,
            repetition_penalties=rep,
            max_spec_len=metadata.max_spec_len,
        )
        return logits
