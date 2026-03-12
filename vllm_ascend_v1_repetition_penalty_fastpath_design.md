# vLLM Ascend v1 repetition_penalty fast path 详细设计

- 基线仓: `vllm-project/vllm-ascend`
- Ascend 基线 commit: `fb0d6dd17552f1d77b68b5b52331c0911a872e73`
- upstream 参考: `vllm` `4034c3d32e30d01639459edd3ab486f56993876d` + `main` 的 MRV2 penalties 设计
- 文档日期: `2026-03-12`
- 范围: 只优化 `repetition_penalty`，不把 `frequency_penalty` / `presence_penalty` 一起回移

## 1. 目标与结论

### 1.1 目标

把 v2 / main 的“prefill 一次建表, decode 增量更新”的思路回移到 Ascend v1, 但只解决 `repetition_penalty` 这个热点。

### 1.2 最终结论

不要把 MRV2 的 `PenaltiesState + output_bin_counts` 整套搬回 v1。最合适的实现是:

1. 新增一个 `req_id` 维度的常驻 `RepetitionPenaltyStateV1`
2. 只维护一个 union `seen bitmap`, 表示“prompt + 已提交 output 是否出现过”
3. 新请求 / streaming request / 长度回退时做一次 rebuild
4. 普通 decode 和 spec decode 只对本 step 新增 token 做增量 OR
5. sampler 只在“纯 repetition-only batch”上走 fast path
6. async scheduling 第一版直接 fallback 到 legacy `apply_all_penalties`
7. spec bonus token 采样第一版继续走 legacy, 先只优化 target logits

## 2. 现状与瓶颈

### 2.1 Ascend v1 当前采样链路

- `vllm_ascend/worker/model_runner_v1.py` 在初始化时实例化 `AscendSampler()`
- 当 speculative decoding 开启时, `_set_up_drafter()` 里再包一层 upstream `RejectionSampler(self.sampler)`
- Ascend 自己的 `_sample()` 直接调用 `self.sampler(...)` 或 `self.rejection_sampler(...)`
- `_bookkeeping_sync()` 会把最终 accepted token 写回 `input_batch.token_ids_cpu` 和 `req_state.output_token_ids`

### 2.2 upstream v1 现在为什么慢

`vllm/v1/sample/sampler.py` 和 `vllm/v1/sample/rejection_sampler.py` 最终都会走 `apply_all_penalties(...)`。

`apply_all_penalties(...)` 的代价主要有两段:

1. 每一步把 Python `output_token_ids: list[list[int]]` 重新 pad 成 tensor
2. 再调用底层 `apply_penalties(...)` 对 prompt/output 历史重新做统计

upstream 在 `vllm/v1/sample/ops/penalties.py` 里已经明确写了:

> The penalties implementation is currently quite inefficient and will be reworked anyhow.

### 2.3 为什么不能把 cache 绑在 batch slot 上

`InputBatch` 的 `add_request()` / `remove_request()` / `condense()` / `_may_reorder_batch()` 会持续改变 req 在 persistent batch 里的 index。与此同时, `GPUModelRunner._update_streaming_request()` 还会把旧 output 并入新 prompt, 然后清空 `req_state.output_token_ids`。

因此 penalty cache 不能跟 `req_index` 死绑定, 必须跟稳定的 `req_id` 绑定, 每一步再构造一次 batch 到 state 的映射。

## 3. 设计边界

### 3.1 本方案明确做的事

- 只优化 `repetition_penalty`
- 保留 bad_words / allowed_token_ids / custom logits processors 的现有顺序和语义
- 保留现有 request 生命周期和 scheduler 接口
- 不引入 MRV2 的 `output_bin_counts`

### 3.2 本方案明确不做的事

- 不同时优化 `frequency_penalty` / `presence_penalty`
- 第一版不支持 async scheduling fast path
- 第一版不优化 bonus token 的 repetition penalty
- 第一版不删除 `prompt_token_ids` metadata, 避免 legacy fallback 时断言失败

## 4. 核心设计

### 4.1 数据结构

新增文件: `vllm_ascend/sample/repetition_penalty.py`

核心状态类:

```python
class RepetitionPenaltyStateV1:
    req_id_to_state_idx: dict[str, int]
    free_state_indices: list[int]

    words_per_row: int = ceil(vocab_size / 32)

    # CPU pinned mirror, rebuild 和增量更新都先写这里
    seen_mask_cpu_tensor: torch.Tensor  # [max_num_reqs, words_per_row], int32
    seen_mask_cpu: np.ndarray

    # Device 常驻拷贝, penalty kernel 直接读取
    seen_mask_gpu: torch.Tensor         # [max_num_reqs, words_per_row], int32

    cached_prompt_len: np.ndarray       # [max_num_reqs], int32
    cached_total_len: np.ndarray        # [max_num_reqs], int32

    batch_state_idx_cpu: np.ndarray     # [max_num_reqs], int32, invalid = -1
    batch_state_idx_gpu: torch.Tensor   # [max_num_reqs], int32
```

### 4.2 为什么只需要一个 bitmap

对 repetition penalty 而言, 只需要知道 token 是否出现在 `prompt ∪ committed_output` 中, 不需要知道出现次数。

缩放规则是:

```text
if token in seen:
    if logit > 0: logit /= repetition_penalty
    else:         logit *= repetition_penalty
else:
    no-op
```

因此不需要:

- `prompt_bin_mask + output_bin_counts`
- `prompt_bin_mask + output_bin_mask`

只需要一个 union `seen_mask`。

### 4.3 内存公式与验算

设:

```text
words_per_row = ceil(vocab_size / 32)
bitmap_bytes_per_row = words_per_row * 4
bitmap_gpu_bytes = max_num_reqs * bitmap_bytes_per_row
bitmap_cpu_plus_gpu_bytes = 2 * bitmap_gpu_bytes
counts_bytes = max_num_reqs * vocab_size * 4
```

代入 `max_num_reqs = 1024`, `vocab_size = 128256`:

```text
words_per_row = ceil(128256 / 32) = 4008
bitmap_bytes_per_row = 4008 * 4 = 16032 B
bitmap_gpu_bytes = 1024 * 4008 * 4 = 16416768 B ~= 15.656250 MiB
bitmap_cpu_plus_gpu_bytes = 2 * 1024 * 4008 * 4 = 32833536 B ~= 31.312500 MiB
counts_bytes = 1024 * 128256 * 4 = 525336576 B ~= 501.000 MiB
counts / single_bitmap = 32.0x
```

验算:

- 单请求 bitmap 行大小 = `4008 * 4 = 16032` B
- `16032 * 1024 = 16416768` B, 与总量一致

结论:

- 单 bitmap 的 device 占用约 `15.66 MiB`
- CPU + device 镜像总共约 `31.31 MiB`
- 相比 `output_bin_counts` 的 `501.0 MiB`, 量级差约 `32x`

## 5. 生命周期与控制流

### 5.1 状态与生命周期绑定到 req_id

state 只对 `repetition_penalty != 1.0` 的请求分配。

生命周期规则:

1. **新请求**: 分配 `state_idx`, 用 `token_ids_cpu[:num_tokens_no_spec]` 一次 rebuild
2. **正常 decode**: 在 `_bookkeeping_sync()` 后, 对 accepted token 增量 OR
3. **resumed request**: 若长度不变, 直接复用旧 state; 若长度增长, 只把 suffix 增量 OR
4. **streaming request**: 因为旧 output 被并入新 prompt, 强制 rebuild
5. **长度回退 / token 被丢弃**: 强制 rebuild
6. **finished request**: 释放 `state_idx`

### 5.2 为什么 hook 在 `_update_states()`

Ascend v1 当前没有 override `_update_states()`, 直接继承 upstream `GPUModelRunner._update_states()`。

但这是最合适的 hook 点, 因为它已经集中处理了:

- finished request 移除
- resumed request re-add
- streaming request update
- `InputBatch.condense()`
- batch reorder
- `refresh_metadata()`

实现方式是: 在 Ascend `model_runner_v1.py` 里新增 override, 先 `super()._update_states(scheduler_output)`, 再同步 repetition state。

### 5.3 普通 decode 的 fast path

1. `_update_states()` 之后, 用当前 `input_batch.req_ids` 生成 `batch_state_idx`
2. `AscendSampler` 保存 `batch_state_idx` 和 `rep_fastpath_enabled`
3. `Sampler.apply_penalties()` 被重载后:
   - 若 batch 不是 repetition-only, 走 legacy
   - 若 `predict_bonus_token=True`, 走 legacy
   - 其余情况调用 `apply_repetition_penalty(...)`
4. `_bookkeeping_sync()` 返回后, 用 `valid_sampled_token_ids` 提交 accepted token 到 state

### 5.4 spec decode 的 fast path

第一版只优化 **target logits**:

- `bonus_logits` 继续走 `self.sampler(..., predict_bonus_token=True)` 的 legacy 分支
- `target_logits` 在 `AscendRejectionSampler.apply_penalties()` 里走 repetition-only kernel

target kernel 的关键输入:

- `expanded_state_idx = batch_state_idx[repeat_indices]`
- `expanded_local_pos`: 每个 target row 在本请求 draft 序列中的位置, 范围 `[0, num_draft_tokens_i - 1]`
- `flat_draft_token_ids`: 当前 step 的 draft token flatten 结果

每个 target row 的 seen 集合为:

```text
seen(row) = base_seen(req_id) U draft_tokens_before_current_position
```

这样就不需要把 draft token 预先提交进 committed state, 也不需要 `output_bin_counts`。

### 5.5 为什么 async scheduling 第一版必须 fallback

upstream `GPUModelRunner._sample()` 在采样前会先做:

```python
self.input_batch.update_async_output_token_ids()
...
self.input_batch.update_async_spec_token_ids(draft_token_ids_cpu)
```

Ascend 当前的 `_sample()` 没有这两步, 所以 async 模式下 `output_token_ids` / `spec_token_ids` 可能还带 placeholder `-1`。

为了把第一版风险压到最低, 本方案把 async scheduling 直接判成不支持 fast path。

## 6. 文件级改动

### 6.1 必改文件

| 文件 | 类型 | 作用 |
|---|---|---|
| `vllm_ascend/sample/repetition_penalty.py` | 新增 | state, bitmap rebuild/commit, normal/spec penalty kernel |
| `vllm_ascend/sample/rejection_sampler.py` | 新增 | spec target logits repetition-only fast path |
| `vllm_ascend/sample/sampler.py` | 修改 | normal decode repetition-only fast path |
| `vllm_ascend/worker/model_runner_v1.py` | 修改 | state 初始化, lifecycle sync, batch mapping, accepted token commit |

### 6.2 可选 Phase-B 文件

| 文件 | 类型 | 作用 |
|---|---|---|
| `vllm_ascend/worker/npu_input_batch.py` | 可选修改 | 增加 `repetition_only_penalties` helper; 后续若 bonus 也 fast path, 再考虑裁掉 `prompt_token_ids` metadata |

## 7. 具体实现方案

### 7.1 `vllm_ascend/sample/repetition_penalty.py`

建议拆成 4 部分:

1. `RepetitionPenaltyStateV1`
2. CPU rebuild / sync 辅助逻辑
3. normal decode penalty kernel
4. spec decode target penalty kernel + small `mark_seen_tokens` kernel

关键方法建议:

```python
class RepetitionPenaltyStateV1:
    def sync_after_update(...): ...
    def release_requests(req_ids): ...
    def build_batch_context(input_batch, use_async_scheduling): ...
    def apply_repetition_penalty(...): ...
    def apply_repetition_penalty_spec(...): ...
    def commit_valid_tokens(req_ids, valid_sampled_token_ids): ...
```

### 7.2 `vllm_ascend/sample/sampler.py`

保留现有 top-k/top-p 自定义, 只新增 repetition fast path 相关成员:

```python
class AscendSampler(Sampler):
    def __init__(..., rep_penalty_state=None): ...
    def set_repetition_context(self, batch_state_idx, rep_fastpath_enabled): ...
    def apply_logits_processors(...):
        self._predict_bonus_token = predict_bonus_token
        try:
            return super().apply_logits_processors(...)
        finally:
            self._predict_bonus_token = False

    def apply_penalties(...):
        if not rep_fastpath_enabled: return super().apply_penalties(...)
        if self._predict_bonus_token: return super().apply_penalties(...)
        rep_penalty_state.apply_repetition_penalty(...)
```

这样可以复用 upstream 对 allowed_token_ids / bad_words / logits processors 的顺序和语义, 最小化侵入面。

### 7.3 `vllm_ascend/sample/rejection_sampler.py`

新建 `AscendRejectionSampler(RejectionSampler)`。

只 override `apply_penalties()`:

- 非 repetition-only batch: `super().apply_penalties(...)`
- repetition-only batch:
  - `expanded_state_idx = batch_state_idx[repeat_indices]`
  - `expanded_local_pos` 根据 `metadata.num_draft_tokens` 构建
  - `flat_draft_token_ids` 从 `sampling_metadata.spec_token_ids` flatten
  - 调 `rep_penalty_state.apply_repetition_penalty_spec(...)`

### 7.4 `vllm_ascend/worker/model_runner_v1.py`

这是最关键的改动点。

#### 初始化

- 在 `self.sampler = AscendSampler()` 之前或同位置创建 `self.rep_penalty_state`
- `self.sampler = AscendSampler(rep_penalty_state=self.rep_penalty_state)`
- `_set_up_drafter()` 内把 `RejectionSampler(self.sampler)` 改为 `AscendRejectionSampler(self.sampler, self.rep_penalty_state)`

> 注意: `_set_up_drafter()` 发生在 `self.input_batch` 创建之前, 所以 `rep_penalty_state` 不能依赖 `input_batch` 才能初始化的成员。

#### override `_update_states()`

流程建议:

```python
existing_req_ids = set(self.requests.keys())
super()._update_states(scheduler_output)

force_rebuild_req_ids = {
    req.req_id for req in scheduler_output.scheduled_new_reqs
    if req.req_id in existing_req_ids
}

self.rep_penalty_state.release_requests(scheduler_output.finished_req_ids)
batch_state_idx, rep_fastpath_enabled = self.rep_penalty_state.sync_after_update(
    input_batch=self.input_batch,
    force_rebuild_req_ids=force_rebuild_req_ids,
    use_async_scheduling=self.use_async_scheduling,
)
self.sampler.set_repetition_context(batch_state_idx, rep_fastpath_enabled)
if self.speculative_config and get_pp_group().is_last_rank:
    self.rejection_sampler.set_repetition_context(batch_state_idx, rep_fastpath_enabled)
```

#### 在 `sample_tokens()` 里提交 accepted token

`_bookkeeping_sync()` 返回的 `valid_sampled_token_ids` 已经是最终 accepted/recovered/bonus token, 这才是应该提交进 repetition state 的集合。

建议在 `_bookkeeping_sync()` 之后立即执行:

```python
if rep_fastpath_enabled and not self.use_async_scheduling:
    self.rep_penalty_state.commit_valid_tokens(
        req_ids=self.input_batch.req_ids,
        valid_sampled_token_ids=valid_sampled_token_ids,
    )
```

### 7.5 `vllm_ascend/worker/npu_input_batch.py` 的建议

**第一版可以不改** `_make_sampling_metadata()`。

原因:

- current bonus path 仍然 fallback 到 legacy
- legacy `apply_penalties()` 断言 `prompt_token_ids is not None`
- 如果现在就把 rep-only batch 的 `prompt_token_ids` 省掉, bonus 路径会断言失败

因此更稳的做法是:

- 第一版只新增一个 helper property, 例如 `repetition_only_penalties`
- 真正裁剪 `prompt_token_ids` metadata 放到 Phase-B, 等 bonus 也 fast path 之后再做

## 8. 伪代码实现顺序

### 阶段 A: 先打掉主热点

1. 新增 `RepetitionPenaltyStateV1`
2. 修改 `model_runner_v1.py` 初始化和 `_update_states()`
3. 修改 `AscendSampler` 普通 decode fast path
4. 在 `sample_tokens()` 里提交 accepted token

### 阶段 B: 再打 spec target logits

1. 新增 `AscendRejectionSampler`
2. target logits 走 bitmap fast path
3. bonus 继续 legacy

### 阶段 C: 再看 metadata 裁剪

1. 若 bonus 也 fast path
2. 再考虑 `NPUInputBatch._make_sampling_metadata()` 中跳过 `prompt_token_ids`

## 9. 正确性要求

### 9.1 对齐基准

所有 repetition-only 场景都必须与 legacy `apply_all_penalties(...)` 的输出逐元素一致。

### 9.2 覆盖矩阵

1. prompt 命中 / output 命中 / 都不命中
2. 正 logit / 负 logit
3. 同 token 多次出现
4. batch 内混合 `repetition_penalty == 1.0` 与 `!= 1.0`
5. spec decode 下 draft 长度 0 / 1 / 4 / 8
6. streaming request 强制 rebuild
7. resumed request 复用 state
8. 长度回退触发 rebuild
9. bad_words 与 repetition 同时开启
10. async scheduling 下必须完整 fallback

### 9.3 断言建议

```python
torch.testing.assert_close(logits_fast, logits_legacy, atol=0, rtol=0)
```

repetition penalty 只有乘除和位图命中判断, 不应引入额外数值误差。

## 10. 性能预期

旧路径的历史相关额外代价近似为:

```text
T_old_extra ~= O(sum_i L_i)
```

其中 `L_i` 是每个请求当前累计历史长度。

新路径的历史相关额外代价变成:

```text
T_new_extra ~= O(sum_i Delta_i)
```

其中 `Delta_i` 是本 step 新增并提交的 token 数。

- 普通 decode: 通常 `Delta_i = 1`
- spec decode: `Delta_i <= num_spec_tokens + 1`

因此收益主要来自两点:

1. 不再每步把全历史 `output_token_ids` 重新 pad 成 tensor
2. 不再每步重扫 prompt + output 历史

## 11. 风险与回滚

### 11.1 风险

- `streaming request` / `length rollback` 处理不严谨会造成 stale state
- 如果错误地把 draft token 直接提交进 state, spec decode 会过罚
- 如果在 bonus path 提前删掉 `prompt_token_ids`, legacy fallback 会断言失败

### 11.2 回滚开关

建议在 `model_runner_v1.py` 增加一个简单 feature flag:

```python
self.enable_rep_penalty_fastpath = os.getenv(
    'VLLM_ASCEND_ENABLE_REP_PENALTY_FASTPATH', '1'
) != '0'
```

禁用时直接不设置 repetition context, 整批回落到 legacy。

## 12. 推荐落地顺序

1. 先完成 normal decode fast path, 不碰 spec
2. 确认 correctness 和 perf 后再补 `AscendRejectionSampler`
3. 最后再决定是否做 `NPUInputBatch` metadata 裁剪

## 13. Source anchors

- `vllm_ascend/worker/model_runner_v1.py:253` - Ascend v1 初始化 `AscendSampler()`
- `vllm_ascend/worker/model_runner_v1.py:422` - speculative decoding 使用 upstream `RejectionSampler(self.sampler)`
- `vllm_ascend/worker/model_runner_v1.py:1582` - Ascend `_sample()` 当前没有 async repair hook
- `vllm_ascend/worker/model_runner_v1.py:1605-1703` - `_bookkeeping_sync()` 把 accepted token 写回 `token_ids_cpu` 和 `req_state.output_token_ids`
- `vllm/v1/worker/gpu_model_runner.py:2936-2947` - upstream `_sample()` 会先 repair async output/spec token ids
- `vllm/v1/sample/sampler.py:266-318` - normal sampler penalties 走 `apply_all_penalties()`
- `vllm/v1/sample/rejection_sampler.py:254-327` - rejection sampler penalties 也走 `apply_all_penalties()`
- `vllm/v1/sample/ops/penalties.py:23-30` - legacy penalties 每步重建 tensor, 且源码已注明当前实现低效
- `vllm/v1/worker/gpu_input_batch.py:304-852` - `InputBatch` 的 add/remove/condense/refresh_metadata 说明 batch index 不稳定
- `vllm/v1/worker/gpu_input_batch.py:936-986` - async output/spec token repair hooks 在 InputBatch 中
- `vllm/v1/worker/gpu_input_batch.py:1017-1021` - `no_penalties` 的定义
- `vllm/main/vllm/v1/worker/gpu/sample/penalties.py:14-304` - MRV2 penalties state, `prompt_bin_mask`, `output_bin_counts`, `bincount`, spec 增量逻辑
- `vllm/main/vllm/v1/worker/gpu/input_batch.py:465-494` - `post_update()` 在 accepted token commit 时增量更新 state
