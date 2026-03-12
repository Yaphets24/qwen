Package contents
================

1. vllm_ascend_v1_repetition_penalty_fastpath_design.md
   - markdown source of the same design
2. pseudocode/
   - file-by-file pseudocode skeletons

Implementation order recommended in the design:
A. repetition state + normal decode fast path
B. spec target logits fast path
C. optional metadata trimming