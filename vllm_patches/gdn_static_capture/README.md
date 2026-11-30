# GDN static capture (vLLM 0.34.0 overlay)

把 Qwen3.5 结构的 GDN 层（MiniCPM-OCR 的 LLM 有 18 层 GDN、6 层 FA2）录进 breakable 分段 CUDA graph。默认情况下，混合 step（prefill 和投机 decode 在同一批）里，每层 GDN 都要在 eager 模式下发射约 17 个 Triton kernel，这个补丁就是要省掉这部分 CPU 发射开销。

## 来源

- 来自 vLLM PR [#61952](https://github.com/vllm-project/vllm/pull/61952)，它叠在 [#61779](https://github.com/vllm-project/vllm/pull/61779) 之上。两者都已关闭、未合并，原始 diff 见 `upstream_pr61952.diff`。
- 移植到 0.34.0 时改动了以下几处：
  - `gdn_attn.py` 的 import 冲突，手工合入；
  - 上游读取的 `self.checkpoint_alignment` 在 0.34 中不存在，改为要求 `mamba_cache_mode != "align"`，也就是必须关闭前缀缓存；
  - 去掉了只和 Kimi KDA 有关的 `kda_metadata.py`；
  - 在 `_capture_static_core` 里加了一行日志 `capturing static GDN core`，用来确认补丁确实生效。

## 开关

| 环境变量 | 效果 |
|---|---|
| 不设，或 `VLLM_GDN_STATIC_CAPTURE` 不等于 `1` | 使用原版 vLLM，补丁完全不加载 |
| `VLLM_GDN_STATIC_CAPTURE=1` | 加载 `files/` 下的 12 个模块，替换安装版；若未显式设置 `VLLM_USE_BREAKABLE_CUDAGRAPH`，则自动设为 `1` |

- **作用范围**：按进程生效。安装目录 site-packages 不会被修改，同一台机器上其他进程不受影响。
- **挂载方式**：import 钩子挂在 `baseline/harness/server_bootstrap/sitecustomize.py` 中。所有经过 benchmark 启动器的进程（含 spawn 出来的 EngineCore 和 worker）都会执行它。
- **保护机制**：遇到以下任一情况，钩子会拒绝替换、打印原因，然后按原版运行：
  - 安装的 vLLM 版本与 `MANIFEST.json` 不一致；
  - 任一原文件的 sha256 与记录值不一致；
  - 这些模块在钩子安装前已被 import。
- **确认生效**：日志里应同时出现下面两行。
  - `[gdn_static_capture] enabled in pid ...`（每个进程一行）
  - `capturing static GDN core: tokens=...`（每个 graph 档位一行）

## 对比实验

```bash
tmux new -s gdn "bash vllm_patches/gdn_static_capture/run_compare.sh"   # 默认 N=500，三臂各 2 轮
```

脚本会在 `runs/diag_<时间>_gdn_static_capture/` 下为每一臂写出 `info.json` 和 `trace.jsonl`。gdn 臂的结束行里，`overlay_pids` 应 ≥ 2（driver 和 EngineCore 各一个），`gdn_captures` 应 > 0。

注意：开关必须在**生成引擎配置的那个进程**（driver）里生效。只在子进程里打开 breakable 模式时，父子两边的模式不一致，录制时会报 `operation not permitted when stream is capturing`。`run_offline_concurrency8.sh` 和 `run_compare.sh` 都已经把 `server_bootstrap` 放进了 driver 的 `PYTHONPATH`。

## 生效条件

以下条件全部满足时，GDN 才会进入 graph；任一不满足，就自动退回原来的 eager 路径，结果依然正确：

- CUDA，GDN prefill 后端为 Triton/FLA。在 Ampere/Ada（SM80/86/89）上 vLLM 会自动选它；SM90 及以后的架构会改用 FlashInfer/CuteDSL，补丁不生效。
- 关闭前缀缓存（`enable_prefix_caching=False`）。
- `cudagraph_mode` 包含 PIECEWISE（默认的 `FULL_AND_PIECEWISE` 满足）。
- 该 step 的 token 数不超过 `max_prefill_cudagraph_capture_tokens`。建议设为与 `max_num_batched_tokens` 相同的值，例如 2048。

## 调参

graph 里的 GDN 每一步都会按 `max_num_seqs` 行来启动 kernel，空行会立即退出，但 GPU 开销仍随这个值增大。上游在 L40 上用默认值时出现过 TTFT 变慢。因此 `max_num_seqs` 应设成接近实际并发，我们 8 并发就用 8。

## 换环境时

- **vLLM 版本变化**：钩子会自动拒绝加载补丁，需要按新版本重新移植。
- **换 GPU 架构**：见上面「生效条件」。
- **并发变化**：调整 `max_num_seqs` 和 prefill capture 上限即可。
