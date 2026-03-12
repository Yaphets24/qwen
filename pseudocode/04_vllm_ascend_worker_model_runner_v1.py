"""
Target file: vllm_ascend/worker/model_runner_v1.py
Type: modify existing file
Status: pseudocode / design skeleton
"""

from __future__ import annotations

import os

from vllm.v1.sample.rejection_sampler import RejectionSampler  # replaced below
from vllm_ascend.sample.repetition_penalty import RepetitionPenaltyStateV1
from vllm_ascend.sample.rejection_sampler import AscendRejectionSampler
from vllm_ascend.sample.sampler import AscendSampler


class NPUModelRunner(GPUModelRunner):
    def __init__(self, vllm_config, device):
        # existing init logic ...
        self.enable_rep_penalty_fastpath = (
            os.getenv('VLLM_ASCEND_ENABLE_REP_PENALTY_FASTPATH', '1') != '0'
        )

        vocab_size = vllm_config.model_config.get_vocab_size()
        self.rep_penalty_state = RepetitionPenaltyStateV1(
            max_num_reqs=self.max_num_reqs,
            vocab_size=vocab_size,
            device=self.device,
        )

        self.sampler = AscendSampler(rep_penalty_state=self.rep_penalty_state)
        # existing init logic continues ...

    def _set_up_drafter(self):
        # existing speculative setup ...
        if self.speculative_config and get_pp_group().is_last_rank:
            self.drafter = self._get_drafter()
            self.rejection_sampler = AscendRejectionSampler(
                self.sampler,
                self.rep_penalty_state,
            )
        # existing tail logic ...

    def _update_states(self, scheduler_output):
        existing_req_ids = set(self.requests.keys())
        super()._update_states(scheduler_output)

        if not self.enable_rep_penalty_fastpath:
            self.sampler.set_repetition_context(None, False)
            if self.speculative_config and get_pp_group().is_last_rank:
                self.rejection_sampler.set_repetition_context(None, False)
            return

        force_rebuild_req_ids = {
            req.req_id
            for req in scheduler_output.scheduled_new_reqs
            if req.req_id in existing_req_ids
        }

        self.rep_penalty_state.release_requests(scheduler_output.finished_req_ids)
        batch_context = self.rep_penalty_state.sync_after_update(
            input_batch=self.input_batch,
            force_rebuild_req_ids=force_rebuild_req_ids,
            use_async_scheduling=self.use_async_scheduling,
        )

        self.sampler.set_repetition_context(
            batch_context.batch_state_idx,
            batch_context.rep_fastpath_enabled,
        )
        if self.speculative_config and get_pp_group().is_last_rank:
            self.rejection_sampler.set_repetition_context(
                batch_context.batch_state_idx,
                batch_context.rep_fastpath_enabled,
            )

    def _sample(self, logits, spec_decode_metadata):
        sampling_metadata = self.input_batch.sampling_metadata

        # Phase A/B keep async scheduling on legacy path to avoid placeholder bugs.
        if self.use_async_scheduling:
            self.sampler.set_repetition_context(None, False)
            if self.speculative_config and get_pp_group().is_last_rank:
                self.rejection_sampler.set_repetition_context(None, False)

        if spec_decode_metadata is None:
            if lmhead_tp_enable() and logits is not None:
                logits = logits[: self.input_batch.num_reqs]
            return self.sampler(logits=logits, sampling_metadata=sampling_metadata)

        if lmhead_tp_enable() and logits is not None:
            logits = logits[: len(spec_decode_metadata.logits_indices)]
        return self.rejection_sampler(
            spec_decode_metadata,
            None,
            logits,
            sampling_metadata,
        )

    @torch.inference_mode()
    def sample_tokens(self, grammar_output):
        # existing logic ...
        (
            logprobs_lists,
            valid_sampled_token_ids,
            prompt_logprobs_dict,
            req_ids_output_copy,
            req_id_to_index_output_copy,
            invalid_req_indices,
        ) = self._bookkeeping_sync(
            scheduler_output,
            sampler_output,
            logits,
            hidden_states,
            scheduler_output.total_num_scheduled_tokens,
            spec_decode_metadata,
        )

        # Commit only final accepted/recovered/bonus tokens.
        if (
            self.enable_rep_penalty_fastpath
            and not self.use_async_scheduling
            and self.sampler.rep_fastpath_enabled
        ):
            self.rep_penalty_state.commit_valid_tokens(
                req_ids=self.input_batch.req_ids,
                valid_sampled_token_ids=valid_sampled_token_ids,
            )

        # existing draft proposal + return logic ...
