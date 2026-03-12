"""
Target file: vllm_ascend/sample/repetition_penalty.py
Type: new file
Status: pseudocode / design skeleton
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch

INVALID_STATE_IDX = -1


@dataclass
class BatchContext:
    batch_state_idx: torch.Tensor
    rep_fastpath_enabled: bool


class RepetitionPenaltyStateV1:
    def __init__(self, max_num_reqs: int, vocab_size: int, device: torch.device):
        self.max_num_reqs = max_num_reqs
        self.vocab_size = vocab_size
        self.device = device
        self.words_per_row = math.ceil(vocab_size / 32)

        self.req_id_to_state_idx: dict[str, int] = {}
        self.free_state_indices = list(range(max_num_reqs))

        # CPU mirror, pinned so row copies to device stay cheap.
        self.seen_mask_cpu_tensor = torch.zeros(
            (max_num_reqs, self.words_per_row),
            dtype=torch.int32,
            device='cpu',
            pin_memory=True,
        )
        self.seen_mask_cpu = self.seen_mask_cpu_tensor.numpy()

        # Device resident bitmap consumed by the penalty kernel.
        self.seen_mask_gpu = torch.zeros(
            (max_num_reqs, self.words_per_row),
            dtype=torch.int32,
            device=device,
        )

        self.cached_prompt_len = np.full(max_num_reqs, -1, dtype=np.int32)
        self.cached_total_len = np.full(max_num_reqs, -1, dtype=np.int32)

        self.batch_state_idx_cpu = np.full(max_num_reqs, INVALID_STATE_IDX, dtype=np.int32)
        self.batch_state_idx_gpu = torch.full(
            (max_num_reqs,), INVALID_STATE_IDX, dtype=torch.int32, device=device
        )

    # ---------------- lifecycle ----------------

    def release_requests(self, req_ids: list[str]) -> None:
        for req_id in req_ids:
            state_idx = self.req_id_to_state_idx.pop(req_id, None)
            if state_idx is None:
                continue
            self.free_state_indices.append(state_idx)
            self.cached_prompt_len[state_idx] = -1
            self.cached_total_len[state_idx] = -1
            self.seen_mask_cpu[state_idx].fill(0)
            self.seen_mask_gpu[state_idx].zero_()

    def _alloc_state_idx(self, req_id: str) -> int:
        assert self.free_state_indices, 'repetition state exhausted'
        state_idx = self.free_state_indices.pop()
        self.req_id_to_state_idx[req_id] = state_idx
        return state_idx

    def _cpu_or_token(self, state_idx: int, token_id: int) -> None:
        word = token_id >> 5
        bit = 1 << (token_id & 31)
        self.seen_mask_cpu[state_idx, word] |= np.int32(bit)

    def _rebuild_row_cpu(self, state_idx: int, token_ids: np.ndarray, total_len: int) -> None:
        row = self.seen_mask_cpu[state_idx]
        row.fill(0)
        for token_id in token_ids[:total_len]:
            if 0 <= int(token_id) < self.vocab_size:
                self._cpu_or_token(state_idx, int(token_id))

    def _append_suffix_cpu(self, state_idx: int, suffix: np.ndarray) -> None:
        for token_id in suffix:
            if 0 <= int(token_id) < self.vocab_size:
                self._cpu_or_token(state_idx, int(token_id))

    def _copy_rows_to_device(self, touched_rows: list[int]) -> None:
        if not touched_rows:
            return
        rows = torch.tensor(sorted(set(touched_rows)), dtype=torch.long, device='cpu')
        self.seen_mask_gpu[rows.to(self.device)] = self.seen_mask_cpu_tensor[rows].to(
            self.device, non_blocking=True
        )

    def sync_after_update(
        self,
        input_batch,
        force_rebuild_req_ids: set[str],
        use_async_scheduling: bool,
    ) -> BatchContext:
        rep_supported_batch = (
            not use_async_scheduling
            and len(input_batch.frequency_penalties_reqs) == 0
            and len(input_batch.presence_penalties_reqs) == 0
            and len(input_batch.repetition_penalties_reqs) > 0
        )

        self.batch_state_idx_cpu.fill(INVALID_STATE_IDX)
        touched_rows: list[int] = []

        for req_index, req_id in enumerate(input_batch.req_ids):
            rep = float(input_batch.repetition_penalties_cpu[req_index])
            prompt_len = int(input_batch.num_prompt_tokens[req_index])
            total_len = int(input_batch.num_tokens_no_spec[req_index])

            if rep == 1.0:
                # No repetition penalty on this request. Free any stale state.
                self.release_requests([req_id])
                continue

            state_idx = self.req_id_to_state_idx.get(req_id)
            if state_idx is None:
                state_idx = self._alloc_state_idx(req_id)
                self._rebuild_row_cpu(
                    state_idx, input_batch.token_ids_cpu[req_index], total_len
                )
                touched_rows.append(state_idx)
            else:
                force_rebuild = (
                    req_id in force_rebuild_req_ids
                    or prompt_len != self.cached_prompt_len[state_idx]
                    or total_len < self.cached_total_len[state_idx]
                )
                if force_rebuild:
                    self._rebuild_row_cpu(
                        state_idx, input_batch.token_ids_cpu[req_index], total_len
                    )
                    touched_rows.append(state_idx)
                elif total_len > self.cached_total_len[state_idx]:
                    old_total = self.cached_total_len[state_idx]
                    suffix = input_batch.token_ids_cpu[req_index, old_total:total_len]
                    self._append_suffix_cpu(state_idx, suffix)
                    # Small suffix; row copy is still acceptable here.
                    touched_rows.append(state_idx)

            self.cached_prompt_len[state_idx] = prompt_len
            self.cached_total_len[state_idx] = total_len
            self.batch_state_idx_cpu[req_index] = state_idx

        self._copy_rows_to_device(touched_rows)
        self.batch_state_idx_gpu[: input_batch.num_reqs].copy_(
            torch.from_numpy(self.batch_state_idx_cpu[: input_batch.num_reqs]).to(self.device),
            non_blocking=False,
        )
        return BatchContext(
            batch_state_idx=self.batch_state_idx_gpu[: input_batch.num_reqs],
            rep_fastpath_enabled=rep_supported_batch,
        )

    # ---------------- commit accepted tokens ----------------

    def commit_valid_tokens(self, req_ids: list[str], valid_sampled_token_ids: list[list[int]]) -> None:
        updates_state_idx: list[int] = []
        updates_token_id: list[int] = []
        for req_id, token_ids in zip(req_ids, valid_sampled_token_ids):
            if not token_ids:
                continue
            state_idx = self.req_id_to_state_idx.get(req_id)
            if state_idx is None:
                continue
            for token_id in token_ids:
                token_id = int(token_id)
                if 0 <= token_id < self.vocab_size:
                    self._cpu_or_token(state_idx, token_id)
                    updates_state_idx.append(state_idx)
                    updates_token_id.append(token_id)
                    self.cached_total_len[state_idx] += 1

        if not updates_state_idx:
            return

        # Pseudocode: use a tiny device kernel that ORs one bit per accepted token.
        mark_seen_tokens(
            seen_mask=self.seen_mask_gpu,
            state_idx=torch.tensor(updates_state_idx, dtype=torch.int32, device=self.device),
            token_ids=torch.tensor(updates_token_id, dtype=torch.int32, device=self.device),
        )

    # ---------------- penalty apply ----------------

    def apply_repetition_penalty(
        self,
        logits: torch.Tensor,
        batch_state_idx: torch.Tensor,
        repetition_penalties: torch.Tensor,
    ) -> None:
        apply_repetition_penalty_kernel(
            logits=logits,
            state_idx=batch_state_idx,
            repetition_penalties=repetition_penalties,
            seen_mask=self.seen_mask_gpu,
            vocab_size=self.vocab_size,
        )

    def apply_repetition_penalty_spec(
        self,
        logits: torch.Tensor,
        expanded_state_idx: torch.Tensor,
        expanded_local_pos: torch.Tensor,
        flat_draft_token_ids: torch.Tensor,
        repetition_penalties: torch.Tensor,
        max_spec_len: int,
    ) -> None:
        apply_repetition_penalty_spec_kernel(
            logits=logits,
            expanded_state_idx=expanded_state_idx,
            expanded_local_pos=expanded_local_pos,
            flat_draft_token_ids=flat_draft_token_ids,
            repetition_penalties=repetition_penalties,
            seen_mask=self.seen_mask_gpu,
            vocab_size=self.vocab_size,
            max_spec_len=max_spec_len,
        )


# ------------------------------------------------------------------
# The three kernels below are intentionally pseudocode.
# On Ascend you can implement them with a custom NPU kernel / AscendC op,
# or with the local kernel mechanism you already use for other sample ops.
# ------------------------------------------------------------------


def mark_seen_tokens(seen_mask, state_idx, token_ids):
    """One OR update per accepted token.

    For each update i:
        word = token_ids[i] >> 5
        bit  = 1 << (token_ids[i] & 31)
        seen_mask[state_idx[i], word] |= bit
    """
    pass


def apply_repetition_penalty_kernel(logits, state_idx, repetition_penalties, seen_mask, vocab_size):
    """Normal decode penalty kernel.

    Pseudocode per (row, vocab_block):
        sid = state_idx[row]
        if sid == INVALID_STATE_IDX: return
        rep = repetition_penalties[row]
        if rep == 1.0: return
        seen = unpack_bits(seen_mask[sid, packed_words_for_block])
        block_logits = logits[row, block]
        scale = where(seen, rep, 1.0)
        block_logits *= where(block_logits > 0, 1.0 / scale, scale)
        store(block_logits)
    """
    pass


def apply_repetition_penalty_spec_kernel(
    logits,
    expanded_state_idx,
    expanded_local_pos,
    flat_draft_token_ids,
    repetition_penalties,
    seen_mask,
    vocab_size,
    max_spec_len,
):
    """Spec target logits penalty kernel.

    Rows are laid out request by request, so for a row whose local_pos == p:
        request_row_start = row - p
        base_seen = seen_mask[expanded_state_idx[row]]
        draft_seen = union(flat_draft_token_ids[request_row_start : request_row_start + p])
        seen = base_seen U draft_seen
        apply the same repetition rule as the normal kernel

    Draft tokens are NOT committed into `seen_mask`; they only participate
    transiently while the target logits for this step are evaluated.
    """
    pass
