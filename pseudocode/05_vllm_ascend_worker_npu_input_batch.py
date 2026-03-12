"""
Target file: vllm_ascend/worker/npu_input_batch.py
Type: optional phase-B modification
Status: pseudocode / design skeleton
"""

from __future__ import annotations

from vllm.v1.sample.metadata import SamplingMetadata


class NPUInputBatch(InputBatch):
    @property
    def repetition_only_penalties(self) -> bool:
        return (
            len(self.repetition_penalties_reqs) > 0
            and len(self.frequency_penalties_reqs) == 0
            and len(self.presence_penalties_reqs) == 0
        )

    def _make_sampling_metadata(self) -> SamplingMetadata:
        metadata = super()._make_sampling_metadata()

        # Phase A/B recommendation:
        # keep prompt_token_ids intact, because bonus-token sampling still falls
        # back to legacy repetition logic and legacy asserts prompt_token_ids != None.
        #
        # Phase C (optional): after bonus-token fast path exists, build a reduced
        # SamplingMetadata for repetition-only batches and skip prompt_token_ids H2D.
        return metadata
