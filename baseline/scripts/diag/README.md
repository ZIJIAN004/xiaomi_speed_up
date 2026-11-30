# 原版 vLLM 配置诊断

这些脚本用来测试原版 vLLM 在不同引擎配置下的速度。所有配置都走和 `baseline/harness/offline_backend.py` 相同的引擎路径。对 vLLM 本身打补丁的实验见 `vllm_patches/`。

| 文件 | 用途 |
|---|---|
| `diag_spec_trace.py` | 单次运行的入口。引擎参数用 `DIAG_ENGINE_OVERRIDES`（JSON）覆盖。输出 `info.json`（吞吐、TTFT/延迟分位数、接受长度）和 `trace.jsonl`（逐请求的 token、文本，以及每步接受/起草的数量） |
| `diag_common.sh` | 公共默认值：模型、manifest、DSpark draft、GPU1、8 workers、N=500。都可以用环境变量覆盖 |
| `run_prefix_cache_ab.sh` | 前缀缓存开/关交替运行，`ROUNDS` 轮 |
| `run_prefill_cudagraph.sh` | prefill CUDA graph 设置对比，用 `VARIANTS` 选择要跑的变体 |

用法：在 tmux 里运行，例如 `tmux new -s pc "N=500 bash baseline/scripts/diag/run_prefix_cache_ab.sh"`。输出写到 `runs/diag_<时间>_<名字>/`，可以用 `OUT=` 指定。
