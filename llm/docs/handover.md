# projects/llm — 通用 GGUF 推理 + OpenAI 标准接口 移交文档

> 状态：host 全链已测；orin.nano 板上 `--gen`/`--selftest` 已测（经 gpud），decode 性能见 §4a；**`-s` HTTP 服务板测未完成**；改动已 commit、未 push。最后更新 2026-11-29。
> 前身：`projects/qwen`（Qwen3-4B 专用）+ `projects/llama`（Llama-3.2-1B 专用），两者已被本项目取代，**专用移交文档已移除**，板端基础设施事实并入本文 §4。
> 接手先读本文 + `projects/kuda`。

## 1. 这是什么

- **libllm**（`libs/engine`）：通用 GGUF dense 推理引擎。按 `general.architecture` 自动选择架构变体（rope 布局、QK-norm、qkv bias、fused 权重、norm+1、softcap、post-norms、chat 模板、EOS 集合），一套解码图跑多家族模型。KUDA → GA10B GPU。
- **llm**（`bin/llm`）：CLI。**默认直接进交互式 chat**（多轮历史、流式打印、exit/quit 退出、空行跳过）；**`-s` 启动 OpenAI HTTP 服务**（与 llm_server 同一份代码链入，`--port N` 默认 8080）；另保留 `--gen/--raw/--selftest/--turn/--prof` 等与 llama_llm/qwen_llm 同款用法，含 7 家族合成自检。
- **llm_server**（`bin/llm_server`）：独立 HTTP 服务二进制（同一 `llm_server.c`，`-DLLM_SERVER_STANDALONE` 包一层 main），对外提供 **OpenAI 标准接口**（`/v1/models`、`/v1/chat/completions`、`/v1/completions`），流式（SSE）与非流式都支持。同一份 C 源码经 `-DLLM_HOST -DKUDA_SIM` 可在 macOS/Linux host 编译，用于协议级验证。

自研驱动 API 命名为 **KUDA**，与 NVIDIA CUDA 商标独立，不 CUDA 源码兼容。cubin 内 `$__cuda_sm3x_*` 为 nvcc 内部 libdevice 符号（NVIDIA 产物，保留）。

## 2. 支持架构（arch_def 表，libs/engine/src/llm.c）

| arch | rope | 特有处理 | chat 模板 |
|---|---|---|---|
| llama | 交错对 + rope_freqs（llama3 缩放） | tied output 可选 | vocab 含 `<\|start_header_id\|>` → LLAMA3，否则 CHATML(llama2) |
| mistral | 交错对（无缩放） | sliding_window 截断 ctx | MISTRAL（`[INST]`） |
| qwen2 | NeoX | qkv bias、untied output.weight | CHATML |
| qwen3 | NeoX | per-head QK-norm | CHATML |
| gemma | NeoX | norm γ+1（上传时折叠）、embd×sqrt(E)、final softcap 30 | GEMMA |
| gemma2 | NeoX | gemma 全部 + post_attention/post_ffn norms + attn softcap 50 | GEMMA |
| phi3 | NeoX | fused attn_qkv、fused ffn_up([gate;up]) | PHI3 |
| qwen35 | NeoX（前 rope.dimension_count 维） | 混合：gated delta net 线性注意力层 + 每 4 层一个带门控的全注意力层；可选 MTP 块（§5b） | CHATML |

- 量化：Q4_K_M（Q4_K+Q6_K）/Q6_K/F32/F16/BF16（沿 libllmgguf 反量化 GEMV，逐 block 在线反量化）。Q8_0（以及 qwen35 的 Q5_K）没有 GEMV 核，上传时反量化成 F32 行（`f32_on_device`）。
- 维度约束：E、FF、QD 须 %256（GEMV kernel 约束）。
- **gemma 系 head_dim=256 > GQA_MAX_HD=128**：attention 落到 legacy 1-thread-per-head 路径，**正确但慢**（推断，未上板计时）。
- ctx 默认 cap **2048**（KV fp32 显存约束，`--ctx` 可覆盖）；mistral 再按 sliding_window 收紧。
- tokenizer：libllmtok 统一 gpt2 BPE + SPM unigram；specials 原子匹配；llama3 系 digits3 切分；EOS 由 arch_def eos_marks 经 vocab 精确解析（如 `<|eot_id|>`/`<end_of_turn>`/`<|endoftext|>`）。
- 采样：temp≤0 贪心；否则 /T + top_k/top_p + xorshift64*（seed 0 → 固定金种子）。stop 字符串采用 hold-back 缓冲（保留 max_stop-1 字节），命中截断并 finish_reason=stop。
- 基准模型规格（已测）：**Llama-3.2-1B-Instruct Q4_K_M**（0.74GiB）16L/E2048/FF8192/32q:8kv/hd64/vocab128256，tied embd，rope_scaling llama3（factor32/high4/low1/orig8192），bos 128000、eos 128009 `<|eot_id|>`；**Qwen3-4B-Instruct-2507 Q4_K_M**（2.5GB）36L/E2560/FF9728/32q:8kv/hd128/vocab151936。

## 3. 代码地图

| 位置 | 内容 |
|---|---|
| `libs/gguf` | GGUF v3 解析 + 反量化（自 llama 项目通用化，去掉模型专属校验器） |
| `libs/tok` | 统一 tokenizer（gpt2 BPE + SPM），chat 模板渲染在 engine 内 |
| `libs/engine` | **通用引擎 llm.c**：arch_def / cfg_read / weights_bind+upload / step / forward_batch / double 参考实现 / 采样 / generate / llm_chat |
| `include/llm.h` | 对外 API：llm_load/llm_free/llm_chat/llm_complete/llm_step/llm_batch/llm_ref_forward |
| `bin/llm` | CLI：默认交互式 chat / `-s` HTTP 服务 / --gen / --raw + 7 家族×{F32,量化} 合成自检（合成 GGUF 生成器内置） |
| `bin/llm_server` | OpenAI HTTP 服务（详见 §5） |
| `scripts/run_sim_selftest.sh` | host KUDA_SIM 编译 + 312 项自检（真 nvcc cubin + fatbin 双 loader） |
| `scripts/build_host_server.sh` | host 编译 llm_server（shim + 真 tinyjson/mstr 源码） |
| `scripts/test_openai.sh` | 协议回归 13 项（urllib） |
| `tests/host/shim` + `vfs_shim.c` | host 兼容层（ewokos_config.h / vfs_readfile） |
| `projects/kuda/libs/kuda/ops` | 算子核（单源：nvcc 出 cubin，`-DKUDA_SIM` 出 C 孪生）。llm 专用：`attention_decode_gqa_sc`（attn softcap，gemma2）、`attention_decode_gqa3`（每 KV 头一个 block）、`argmax_f32`（设备端贪心）、`gemv_an.cu`（add+norm / silu×mul 并入 GEMV 的融合核，见 §4a）、`iq2s_gemv.cu`（q4e MoE IQ2_S 专家量化直传 GEMV，见 §4a）|

产物名与 qwen/llama 项目不冲突：`libllmgguf.a / libllmtok.a / libllm.a`，头文件 `gguf.h / tok.h / llm.h`。

## 4. 关键设计

1. **flag 驱动而非 if-arch 散落**：arch_def 一行描述一个家族；weights_bind 按 flag 拼张量后缀；fused 权重（phi3 attn_qkv / ffn_up）用**共享 tensor_info + row0 偏移的 shadow 指针**，零拷贝复用同一块显存。
2. **gemma norm γ+1 上传时折叠**：host 端 F32 加 1 后再 HtoD，kernel 无需感知；double 参考实现同样 +1，保证对拍口径一致。
3. **softcap 分两级**：attn softcap 走新 kernel `attention_decode_gqa_sc`（仅在需要时加载）；final logits softcap 在 DtoH 后 host 端 tanh（每 token 一次，开销可忽略）。
4. **每进程一个模型**（沿 qwen/llama 约定）；llm_free 完整释放显存/stream/module/ctx，可同进程换载。GPU 属主一次一个；板上如有 gpud 常驻服务，libkuda GA10B 后端经 libga10br 与其对接（沿用现状，未改动）。
5. **对拍体系**：引擎内置 double 精度参考 forward（含全部架构变体），合成自检覆盖 logits（tol 2e-3）、batch==incr（1e-5）、argmax 一致。

### 板端基础设施事实（已测，原 qwen/llama 移交结论并入）

6. **GPU 高地址 DMA 池（block 1）**：BSP `find_memory_pool` 强制 DMA32（<4GB，xHCI/DCE 32 位 DMA 可达范围）；Orin DRAM 从 0x80000000 起，低区装不下大模型。GA10B 经 GMMU 64 位翻译无 DMA32 约束 → `gpu_dma_size` 池从 >4GB carve，注册为 dma block 1（shared，VA=DMA_END）；xHCI/DCE 仍用 block 0（64M）。conf 在 `machines/nvidia/orin.nano/system/etc/basic/kernel/kernel.conf`（2026-11-25 用户改为 **4000M**，原 3584M）。坑：`memory_exclusions` 在 GPU 池 `phy_base=0`（未预留）时会吞掉低池搜索 → 必须 guard `phy_base!=0`。
7. **nfsfsd readahead**：libc `fread` 直通 `read()` 无缓冲（`setvbuf` 空 stub）；GGUF 元数据海量小读若每读 1 RPC 极慢。per-node 1MB 窗口（小读缓存 / ≥256KB 直通 / 写失效）→ ~6.5MB/s。
8. **GMMU 表池 4096**：4KB 小页每 2MB VA = 1 PTE 表，大模型需 >1024 表 → `kuMemAlloc` OOM。扩到 4096（表占池 16MB）。
9. **量化权重常驻 + fp32 KV**：fp32 权重装不下；保持 Q4_K/Q6_K 块态，GEMV 在线反量化（一线程一行）。KV fp32，全量 ctx 不可行 → cap 2048。
10. **GGUF q/k 交错 rope 布局（根因，已测）**：GGUF `attn_q`/`attn_k` 按 ggml 交错布局存储（每头 `deq[2j]=HF[j]`、`deq[2j+1]=HF[half+j]`，HF 原版权重对拍 cos=0.997）；`attn_v`/`attn_output`/`ffn_*` 标准布局。llama/mistral 必须用交错对 rope（`rope_scaled`），llama3 频率再除 `rope_freqs.weight[j]`。用错 NeoX split-half 是退化生成的根因。
11. **板端 decode 早期基线（已测 2026-11-25，Llama-3.2-1B Q4_K_M）**：进程内无桌面 40.33 tok/s；gpud 无桌面 34.74；gpud+GPU 桌面 35.98。Qwen3-4B Q4_K_M 板上 ~2.6 tok/s。此后的优化与现值见 §4a。

## 4a. 板端 decode 性能（Orin Nano / GA10B，经 gpud）

基准：Llama-3.2-1B-Instruct Q4_K_M，`--gen --prompt Count_from_1_to_30_separated_by_commas. --temp 0`。短基准 23 prompt + 64 gen；长上下文加 `--ignore-eos --tokens 1000`。

**历史增量构建值（已测 2026-11-27，gpud 无其它客户端）**：短基准 **99.3 tok/s**（≈10.07 ms/步），1000 token **92.2 tok/s**。2026-11-29 查明该数值依赖 `f93e2466e` 之前的陈旧 `libewoksys` 对象，不能由同一源码树的干净重建复现，不再作为 clean-build 对照基线。

**Qwen3-4B-Instruct-2507 Q4_K_M（已测 2026-11-27，gpud65，桌面安静、decode 期间无其它 gpud 客户）**：同基准 prompt。融合移植前（llm65+ops65）短基准（22 prompt + 64 gen）**27.01 tok/s**、1000 token **24.89 tok/s**。移植后（llm66+ops66）相邻 A/B/A：短 **27.91 / 27.51（对照）/ 27.92**（**+1.5%**，三轮文本 md5 一致）；1000 token **25.21 对 24.88（对照）**（**+1.3%**，尾部文本 md5 一致）；prefill 746→712 ms。Llama 回归 **99.20 tok/s**，全文 md5 `51fb995d…` 与基线逐字节一致。输出正确（1–30 计数；长测过 EOS 后继续生成，同 Llama 行为）。KV fp32 ctx2048 ≈604 MB + 权重 2.32 GiB，总 ~3 GiB 在 4000M GPU 池内。NFS 加载 ~6.5–8 min/次。§4.11 的 ~2.6 tok/s 为优化前旧基线，已被取代。

| 优化 | 提交 | 板测 |
|---|---|---|
| 设备端贪心 argmax（只回传 4 字节）+ Q4/Q6 GEMV 调形 | projects `7a5cf239` | 短 92.5 → 96.3 |
| `attention_decode_gqa3`：每 KV 头一个 block，K/V 行整组只取一次 | projects `9c97bf87` | 注意力 0.245 → 0.104 µs/位置/层；1000 token +10%，短基准不变 |
| launch 信号量睡眠前自旋 20 ms（原 4 ms，长上下文每次排空多付 1 ms 轮询） | machines `1e3d07e6` | 1000 token +12.4% |
| 客户端 `kuLaunchKernel` 打包瘦身（参数窗上栈、核 id 缓存） | projects `577f1de3` | 打包 150 → 85 µs/步；短 96.9 → 97.4 |
| 算子融合：残差加 + RMS norm 并入 QKV GEMV；add + norm + gate/up + silu×mul 并为一次 launch（每层 8 → 5 次） | projects `736d3f34` | 短 97.3 → 99.3（+2.1%）；1000 token 90.57 → 92.24（+1.8%） |
| 融合核移植 Qwen3：KMAX 2560 变体 + qk_norm 走 cs=NULL + mixed warp 上限解除（每层 ~11 → 8 次） | projects `643b87b0` | Qwen 短 27.5 → 27.9（+1.5%）；1000 token 24.88 → 25.21（+1.3%）；Llama 99.2 无回归、md5 一致 |

以上各项 A/B 输出逐字符一致（短 md5 `51fb995d…`，长 md5 `2ed03217…`）。

**2026-11-29 clean-build 退化根因与修复（已板测）**

- 根因：`f93e2466e` 将 `ipc_call()` 的首次忙/未返回重试直接改为 500µs 起步的睡眠退避。gpud 是 single-task 服务，批量 launch RPC 的短等待因此被 tick 量化，GPU 核耗时不变但提交间隙增大。旧 `llm66` 的反汇编是首次重试立即继续，干净构建的 `llm83` 则含 `usleep`，证实旧高性能来自未随源码重编的 `libewoksys`。
- 修复：`ipc_call()` 先 64 次快速轮询，再至多 2048 次 `sched_yield()`，持续冲突后仍进入原有指数睡眠退避；不恢复无界忙等，不改 GPU/DMA/信号量路径。
- 同一 gpud、`ops66.cubin`、相邻 `llm83 → llm84 → llm83 → llm84`：decode **92.08 / 97.82 / 90.83 / 97.04 tok/s**；prefill **218 / 191 / 217 / 192 ms**。修复版两轮均值 97.43，对照两轮均值 91.46，提升 6.5%。四轮输出均为正确的 1–30 计数且文本一致。
- `llm83`/`llm84` 的符号对照只有 `ipc_call` 与 `ipc_call_wait` 大小变化；host 合成自检 312/0。Qwen 与 1000-token 路径本轮未测，不外推。

**2026-11-29 FFN 归一化统计融合（已板测）**

- `an_build<true>` 在写回归一化 x 时同步生成每 32 元素的 sum/max；有序 8-lane `__shfl_sync` 保持原浮点累加顺序，量化 amax 改用 8-lane xor shuffle。移除独立 X/M 扫描、QS 共享数组及两道 `__syncthreads`，两个 FFN 核的 SASS `BAR.SYNC` 5 → 3；QKV 的 `an_build<false>` 生成代码不变。
- 当前源码重建的 host 合成自检对 `ops66`/`ops69` 均为 312/312；独立 C 参考测试在 K=2048/2560 各 1000 轮逐比特一致，ASan/UBSan 无错误。host 自检不执行 GPU-only 分支，正确性以板测为准。
- 同一启动周期、同一 `llm86`，短基准按 `ops69 → ops66 → ops69` 相邻 A/B/A：decode **99.24 / 98.24 / 99.04 tok/s**，prefill **193 / 190 / 190 ms**。候选两轮均值 99.14，对照 98.24，提升约 0.9%；三轮均输出正确的 1–30 计数且文本一致。
- Llama 1000-token 相邻 A/B（`ops66 → ops69`）：decode **91.28 → 92.47 tok/s**（+1.3%），prefill **190 → 187 ms**；均生成 1000 token，过 EOS 后继续输出，全文逐字符一致。Qwen3-4B 本轮未测，不外推。

**融合核（`gemv_an.cu`）**

- `q4k_gemv3r_rope_an` / `q4q6k_gemv3r_rope_an`：每个 block 在共享内存里重建归一化后的 x，分块与运算顺序同 `add_rmsnorm`（256 线程），block 0 负责写回残差和 s，随后进入原 Q4/Q6 GEMV 主体。
- `q4k_ffn_an`：同样重建 x，一个 warp 负责同一 16 行组的 gate 与 up 两行，末尾直接写 `silu(gate)*up`。
- 约束：K ≤ 2048 且 %256，指针 16 字节对齐，packed 权重布局；不满足、`--prof` 开启或 cubin 里没有这些核时，引擎自动走原来的分离路径。
- `*_an_2560` 变体（模板 KMAX=2560，2048 变体 codegen 不变）：覆盖 E=2560 的 qwen3 类模型，按 E 自动选择，旧 cubin 无变体时回退分离路径。qk_norm 模型传 cs=NULL 跳过核内 rope，per-head norm 与 rope_qk 保持分离 launch（顺序：融合 QKV → qk_norm → rope_qk）。mixed Q4/Q6 核按 block 静态分割 Q/K 与 V，需全部 warps 驻留（qwen3 需 384），原 192 上限解除。
- 配套上限：`KUBIN_MAX_KERNELS` 40 → 64（cubin 现 46 个核）、`KUDA_SIM_MAX_PARAMS` 16 → 32（新核 17 个参数）。**gpud 链接同一份 `cubin.h`，必须同代重编**，旧 gpud 会拒收当前 cubin。

**q4e MoE i-quant 专家 GEMV（stage 9，host sim 已测，未板测）**

- 新核 `iq2s_gemv`（`ops/iq2s_gemv.cu`，单源 + KUDA_SIM C 孪生）：IQ2_S 权重按量化字节上传（82 B/256 权重，较 F32 展开省 12.5× 流量），核内按超块即时反量化做点积；码本 `iq2s_grid`（8192 B）经 `ggml_iq2s_grid()` 一次性上传为参数缓冲（不依赖 device-global 重定位）。GPU 路径一 warp 一行、lane 负责一个 8 权重组 + shuffle 归约；sim 孪生为 lane 0 标量参考，反量化数学与 FP 顺序与 `iquant.c deq_iq2_s` 逐位一致（sim 内 `#pragma STDC FP_CONTRACT OFF`，避免 FMA 收缩改变舍入）。
- 引擎接线：q4e MoE 在三层专家张量均为 IQ2_S 且核存在时，整槽 [gate][up][down] 一次 HtoD，gate+up 视作 [2FF,E] 单矩阵；`LLM_Q4E_IQ_GEMV_OFF=1` 强制原 host 反量化→F32 GEMV 正确性路径（cubin 缺核时自动回退）。
- 验证（`LLM_SIM_OPS=1 sh scripts/run_sim_selftest.sh`）：1024 过 / 13 败（13 项为既有失败，无新增）；iq2s 孪生 vs host 反量化+F32 点积逐位一致，iq 路径 vs F32 路径 logits 0 差，q4e IQ2_S logits vs double 参考 ≤2.1e-6，pool ON==OFF 逐位一致。
- **板端前提**：`ops.cubin` 需以 `kuda/scripts/build_cubins.sh`（OrbStack debian VM + nvcc sm_87）同代重建（现 47 核 ≤ 64 上限），gpud 同代重编；本机无 nvcc，GPU 分支仅做 C++ 语法检查，板测未做。其余 i-quant 类型（IQ2_XXS/XS、IQ3_XXS/S、IQ1_S/M、IQ4_XS/NL）、专家 group GEMV、设备端 top-k 等仍走 F32 正确性路径（Q8B/8gen3 的 `ops.q8b` 例外：2026-12-26 起 42 核含全部 iq*_gemv，已板测）。
- **Q8B/8gen3（Adreno 690）板测（2026-12-26）**：新引擎（q4e 预取线程默认关）+ 新 `ops.q8b`（42 核 / 210440 B / md5 `ac54ebe3`），`LLM_ONLY=qwen4exp LLM_SPEC_K=2 /bin/llm --selftest /lib/kuda/ops.q8b` → **478 passed / 0 failed**（F32 + IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/IQ4_XS/IQ4_NL 十个专家变体 + long top_k=16 ctx=100；pool ON==OFF 逐位一致，device route/indexer == host）。
- **raspi5/V3D（VideoCore VII）板测（2026-12-26）**：新增 `KUDACC_V3D` 孪生核 `argmax_f32_parts`（无共享内存，1024 线程各写 `(值比特, 索引)`，引擎 host 按相同 NaN/平局规则归约；经典 `argmax_f32` 缺失时别名到它），贪心解码回到设备端并启用 MTP 投机起草；无设备 argmax 平台（如 `LLM_HOST_ARGMAX=1`）selftest 跳过 MTP 起草/检查点检查而不是报错。真机 `ops.v3d` 55 核（略去 19 核）/ 218844 B / md5 `8c409ba4`，`llm` md5 `2ebd8825`；`LLM_ONLY=qwen35` → **432 passed / 0 failed**（MTP drafting 实际运行：23 drafted、9/14 accepted），`LLM_ONLY=llama,gemma4,qwen3`（子串含 qwen35）→ **700 passed / 0 failed**；修复前完整 selftest 为 1528 passed / 10 failed，10 条失败均在 qwen35 MTP 段落。

**每步预算（已测，短基准，gpud prof）**

- GEMV 占 ≈90%：FFN gate/up 16×221 µs，lm_head（Q6_K，215 MB）≈2.2 ms，down / o-proj / QKV 其余。
- 注意力 16×21 µs；每次 launch 的 GPU 固定成本 ≈5.5 µs，现约 84 次/步。
- 各 GEMV 已在内存总线（≈102.4 GB/s）的 85–97%：FFN ≈85 GB/s，lm_head ≈97 GB/s。每步权重读取量约 805 MB，按满带宽折算下限约 7.9 ms/步（推断）。

**已证伪、不必重试（均已测）**

- GEMV 数字表前导段外提：整段只占 3.6–5.3 µs/launch，上限 +2.2%。
- K 步设备端 token 回馈：约 +0.3%。
- GR 状态方法只发一次：8000 次探针 launch 44179 vs 44310 µs，无差别。
- 建表期间预读首批权重以重叠权重流：重复读不命中缓存，短基准 99.4 → 91.4（预读 1 个超块）/ 90.7（2 个）。

**同步阶段余量（推断）**：FFN 融合核已由 5 道 `BAR.SYNC` 降至 3 道且保持上述逐位测试；继续合并剩余同步阶段尚未实现或验证。

**板测方法**

- A/B 必须同一 gpud、相邻运行、桌面安静；gpud 起来后的第一次运行偏低（95.9 对 97.3），不计入。
- 逐核耗时：`devcmd /dev/gpu prof reset|on` → 运行 → `prof dump|off`；prof 会拉低 tok/s，且引擎在 `--prof` 下不走融合路径。
- 板上 `--selftest` 须在可写目录（如 `/tmp`）执行，会生成合成 GGUF。真 GPU 上为 273 过 / 39 败，39 项全是量化模型的 `batch==incr`（绝对容差 1e-5），融合前后相同，属容差问题而非回归。
- 模型从 NFS 加载约 3–3.5 分钟/次。

## 5. llm_server 设计

- 路由：`GET /v1/models`；`POST /v1/chat/completions`、`POST /v1/completions`；OPTIONS CORS 预检；其余 404。错误体 `{"error":{message,type,code}}`。
- 参数：messages（≤64 条，content 支持 string 或 parts 数组）、prompt、temperature/top_p/top_k/seed、max_tokens（兼容 max_completion_tokens，默认 512）、stop（string 或 array ≤8）、stream。
- 非流式：HTTP/1.0 + Content-Length + 连接即关；流式：HTTP/1.1 `text/event-stream`，chat 首 chunk 仅 role，随后 delta.content，末尾 finish_reason chunk + `data: [DONE]`。usage 三字段齐全。
- 并发：每连接 pthread；推理全局互斥（**请求串行执行**，单 GPU 属主）。客户端断连 → send 失败 → 生成回调 abort。
- **tinyjson 规避（未改系统库）**：系统 tinyjson 序列化器字符串转义未实现、解析器对畸形输入会死循环且不识别负数。llm_server 本地实现：① 自写 sb_t + 全转义 JSON 字符串输出；② 请求体 `\uXXXX`（含代理对）预处理为 UTF-8；③ 严格递归下降解析器（深度≤64）构建 tinyjson var 树，下游仍用 tinyjson getter。
- host 兼容：`LLM_HOST` 分支处理 `sin_addr.s_addr`、SO_REUSEADDR、SIGPIPE 忽略。**EwokOS 无 SO_REUSEADDR 定义**，板端重启服务是否受 TIME_WAIT 影响属推断项，板测确认。

## 5a. 跨请求 prompt KV 复用

chat 与 agent 客户端是无状态的：每个请求重发整段对话，新 prompt 通常以上一请求的 prompt + 输出开头。此前 `generate_ids` 每次从位置 0 逐 token 重新 prefill（非 gemma4 每 token 一次 `step()`），多轮对话和 agent 循环的 prefill 随历史线性增长。思路来自 Tandem（arXiv 2610.26660）面向 GUI agent 的服务策略：以 agent 步为单位，在相邻 prompt 的分叉点续算。Tandem 针对的是线性注意力的递归状态，需要存 checkpoint；这里的模型全是普通 KV 注意力，缓存里的 KV 按绝对位置存放，不需要快照，直接保留公共前缀即可。

- **机制**（`libs/engine/src/llm.c`，`kv_ids`/`kv_n`/`kv_reuse_len`/`kv_keep`）：引擎记下 KV 缓存每个位置对应的 token；新请求取与之最长公共前缀，prefill 从前缀末尾开始。最后一个 prompt token 总是重跑（它的 step 产出 logits）。
- **逐位一致**：只保留"全新 prefill 也会写出同样比特"的位置，即 prompt prefill 本身和单 token decode `step()` 写入的位置。投机解码的多列 `stepT` 舍入不同，其写入位置截断可复用前缀；gemma4 的 prefill 以 3 token 分块，只保留最后一个完整块之前的位置，续算也从块边界开始。所以请求的输出与之前跑过什么无关，与 `LLM_KV_REUSE=0` 逐 token 一致。
- **开关与失效**：`LLM_KV_REUSE=0` 关闭。`llm_step`/`llm_pair`/`llm_triple`/`llm_batch` 直接写缓存，调用即清空已保留前缀；`llm_load`/`llm_free` 重置。
- **观测**：`llm_stats.prompt_cached`；服务端 usage 增加 OpenAI 标准字段 `prompt_tokens_details.cached_tokens`；CLI 统计行显示 `(N cached)`；`--dialog` 每轮行尾增加 `prefill … ms cached …`。
- **范围**：单槽。服务端推理串行，多个客户端交替请求会互相挤掉前缀（结果仍正确，只是少复用）。
- **验证（host，已测）**：合成自检新增 `run_reuse_checks`（长序列 llama F32/量化各 14 项）：分叉 prompt、同 prompt 重发、"prompt + 输出前缀 + 新一轮"、`llm_step` 后失效、投机解码后截断，每项同时核对输出 id 与关闭复用时一致、保留长度等于预期。host sim 没有双列核，投机用例靠 `LLM_SPEC_FORCE=1`（§5b）在 host 上跑；gemma4 在 host 上的既有失败（见 §9）使其分块对齐只能板测。
- **收益（推断，未板测）**：每请求省去 `cached` 个 token 的 prefill。§4a 的 Qwen3-4B 短 prompt prefill 约 712 ms（22 token），每 token 约 30 ms；多轮/agent 场景下 prompt 越长省得越多。

## 5b. Qwen3.5（qwen35）与 MTP 投机解码

来源：Tandem（arXiv 2610.26660）在手机 NPU 上服务 Qwen3.5 GUI agent。这里移植其中与硬件无关的部分：混合模型本身、多 token 验证时循环状态的回滚、MTP 草稿与裁剪草稿头。语义按 llama.cpp `src/models/qwen35.cpp` 与 ggml CPU 算子（`gated_delta_net`、`ssm_conv`、`l2_norm`）。目标模型 Qwen3.5-2B（unsloth `Qwen3.5-2B-MTP-GGUF` Q4_K_M：24 层主干 + 1 个 MTP 块；E 2048，FF 6144；全注意力 8/2 头、hd 256、前 64 维 rope；delta 层 16/16 头、状态 128、卷积核 4；词表 248320，与 `token_embd` 共用）。

### 计算图（`q35_layer` / `q35_forward`）

- 每层：`attn_norm` → 混合注意力 → 残差 → `post_attention_norm`（即 FFN 前的 norm，绑定到 `w_ffn_norm`）→ SwiGLU → 残差。converter 已把 norm 权重 +1，引擎当普通 RMSNorm 用。
- gated delta net 层（`full_attention_interval` 以外的层）：`attn_qkv` → 因果卷积（核 4）+ SiLU → q、k 按 key head 做 L2 归一化 x/√(Σx²+eps) → delta rule（衰减 exp(softplus(α+dt)·A)，β = sigmoid）→ 每个 value head RMSNorm × silu(`attn_gate`) → `ssm_out`。value head h 读 key head h % H_k（GGUF 已按平铺顺序重排 V head）。
- 全注意力层：`attn_q` 每个 head 是 [q_h; gate_h]；q/k RMSNorm；NeoX rope 只转前 `rope.dimension_count` 维（纯文本时 MRoPE 的几个位置分量相同，退化成这个）；注意力输出 × sigmoid(gate) → `attn_output`。
- 上传时：`attn_q` 的行重排成 [全部 q; 全部 gate]，gate 通过行偏移别名 `w_qg` 读，不需要额外的核；Q5_K、Q8_0 反量化成 F32（host 阶段的简便做法，2B 模型多约 300 MB；板测前应补 Q5_K GEMV）。
- KV 只给全注意力层和 MTP 块分配：2B 模型 7 个槽，不是 25 个。

### 新算子（`projects/kuda/libs/kuda/ops`，单源：nvcc 编 GPU，host sim 用 C 孪生）

| 核 | 作用 | 线程划分 |
|---|---|---|
| `ssm_conv_silu` | 因果卷积 + SiLU，更新卷积状态；可选每 token 快照 | 每通道一个 |
| `gdn_step` | delta rule（含 L2 归一化、衰减、β），T 个 token 依次推进；可选快照 | 每个 (value head, 状态列 j)；第 j 列只依赖自身和 q、k，线程间不通信 |
| `rope_neox_part` | 只转前 n_rot 维的 NeoX rope | 每对一个 |
| `sigmoid_mul` | x · sigmoid(g) | 每元素一个 |

门控 RMSNorm 复用 `rmsnorm` + `silu_mul`。四个核已加入 `scripts/ops_all.cu` 和 sim 注册表。**`ops.cubin`（nvcc）与 8gen3 的 `ops.q8b`（GLSL）都还没重新生成，未在任何 GPU 上跑过**；`.cu` 是能直接编译的直译写法，没做性能工作。

### 循环状态与回滚

- delta 层只有一份状态（在序列末尾）。位置 0 的 step 清零；低层钩子必须按位置顺序调用（`llm.h` 已注明）。
- 验证步（`stepT`，T ≤ `Q35_VERIFY_T` = 4）让两个核为前 T−1 个 token 各存一份状态快照，布局与主状态相同。接受 n < T 个时 `q35_keep(n)` 把快照 n−1 拷回主状态（2B 模型每个 delta 层约 1 MB，共 18 层）。KV 照旧：过期位置由下一步覆盖。
- 公开钩子 `llm_keep(e, n)` 配合 `llm_pair` / `llm_triple`；`generate_ids` 接受草稿后自动调用，qwen35 的投机解码因此可用。
- §5a 的公共前缀复用对 qwen35 不够用：状态只存在于上一请求末尾，没有逐位置的快照。qwen35 改用 Tandem 的分叉点 checkpoint（§5c）。

### MTP 草稿

- MTP 块（`blk.<n_layers>`）：`eh_proj([enorm(emb(x_p)); hnorm(h_{p−1})])` → 一个全注意力层（自有 KV 槽）→ `shared_head_norm` → 共享 LM head，预测 x_{p+1}。h 是主干过 `output_norm` 后的隐状态行（与 llama.cpp 的 `t_h_nextn` 一致），位置 0 用零向量。
- 追赶计算：用 MTP 起草时，主干每跑一批位置（prefill、单步、验证步），MTP 块就用 (h_{p−1}, x_p) 把同样的位置跑一遍，让它的 KV 覆盖整个序列；回滚时 h 也回到最后保留的那一行。
- 起草 `llm_draft_mtp`（`llm_params.draft`；CLI 用 `LLM_SPEC=mtp`）：用最后保留的 h 和刚采样的 token 得到第一个草稿；第二个草稿链在 MTP 自己的输出 h 上（Tandem / llama.cpp 对 qwen35 的做法）。`LLM_SPEC_K=2` 时一次起草两个。
- 裁剪草稿头：GGUF 里有 `nextn.draft_head` + `nextn.draft_ids`（I32，由 Tandem 的 `tools/tandem/make_draft_head.py` 生成）时，起草只在这些行上取 argmax，再映射回 token id；验证仍用完整词表，输出不变。2B 模型的完整 head 是 248320 行 Q6_K，每次起草读约 417 MB；裁剪到 32768 行约 55 MB（推断：这决定 MTP 在板上能否净提速，可与 §4a 投机文档"瓶颈在草稿质量"对照）。
- `LLM_SPEC_FORCE=1`：没有多列核时也走投机验证路径（输出相同，没有加速），供 host sim 测试。

### 验证（host，已测 2026-12-05）

合成 qwen35：8 层，第 3、7 层全注意力；H_k = 2、H_v = 4（覆盖 head 平铺）；GQA 2:1；量化版混合 Q4_K/Q5_K/Q6_K/Q8_0；带 MTP 块；长序列量化版另带 64 行裁剪草稿头。

- 逐位置 logits 对双精度参考（按 llama.cpp 语义独立实现，`attn_q` 按文件原始的交错布局读）：误差约 1e-5；batch==incr 逐位为 0；100 位置长序列通过。
- pair/triple 对逐步结果；`llm_keep` 保留 1/2/3 个之后继续单步，对逐步结果：全部通过（host 上误差为 0）。
- MTP logits 逐位置对双精度参考；`llm_triple` + `llm_keep(n)` 之后的 MTP logits；回到位置 0 时读零向量：全部通过。
- 生成：MTP 草稿 k = 1/2、带和不带裁剪草稿头，输出与普通贪心逐 id 一致；在 MTP 追赶开启下用"重放参考答案、每三次错一个"的草稿，覆盖全接受、部分接受、全拒绝，输出一致。
- 定向变异 16 个，全部被测试抓到：V head 映射、卷积状态、衰减、β、部分 rope、Q/gate 重排、输出门控、门控 norm、位置 0 重置、两种回滚错误、MTP 追赶错位、keep 不回退 h、hnorm、shared_head_norm、位置 0 读旧 h。
- 合成模型的 MTP 是随机权重，草稿接受率为 0，说明不了真模型的接受率。

### 与 llama.cpp 对拍、真模型（host，已测 2026-12-05）

独立对照用 Tandem 的 llama.cpp（CPU 编译，WSL）：逐 token `llama_decode` 取每个位置的 logits；MTP 按 Tandem draft-mtp 的方式另开 `LLAMA_CONTEXT_TYPE_MTP` 上下文，用 (h_{p−1}, x_p) 逐位置推进。

- **全 F32 合成 qwen35**（同上结构加 MTP 块，用 gguf-py 生成，两边加载同一文件；F32 权重下 llama.cpp 不量化激活）：主干 24 个位置、MTP 23 个位置，最大差 0.001–0.003（logit 范围约 60–70，相对约 3e-5，与 llama.cpp 默认 F16 KV 缓存的精度相当），top-1/top-5 全部一致。说明语义与 llama.cpp 一致到浮点精度。
- **真模型 Qwen3.5-2B-MTP Q4_K_M**（unsloth，1.33 GB），提示 "The quick brown fox jumps over the lazy dog. The capital of France is"：
  - 分词：两边 15 个 id 完全相同；中文提示（"中国的首都是北京。Qwen3.5 的 MTP 层可以一次预测多个 token。"）22 个 id 也相同。
  - 主干 15 个位置、MTP 14 个位置的 top-1 全部一致，KL 4e-4～3.5e-2；最大差 0.5～1.6（logit 范围 22～33）。在差最大的位置跑双精度参考：引擎对参考 1e-4，llama.cpp 对参考 1.6 / rms 0.31，即差异来自 llama.cpp CPU 把激活量化成 Q8_K，不在引擎。
  - 贪心续写："… The capital of France is Paris. The capital of the United States is Washington, D.C. The capital of the United Kingdom is London. The capital of Canada is Ottawa. The capital"。
  - MTP 草稿（`LLM_SPEC=mtp`，host 上 `LLM_SPEC_FORCE=1`）：32 个 token 与普通贪心逐字相同；接受率 k=1 为 14/18（77.8%），k=2 为 19/24（79.2%）。host sim 没有多列核，验证步不省权重读取，速度数字没有意义；板上收益要等 GPU 算子。
  - host sim 上每 token 约 3 秒（2B，单线程 C 孪生）。

- tokenizer：`tokenizer.ggml.pre=qwen35` 使用 Unicode 16.0.0 的字母、数字和 Mark 分类。字母 run 接受 Mark，标点分支按这些分类确定边界。tokenizer-only GGUF 对拍使用原始 UTF-8 输入，HF tokenizer 的 NFC 结果单独记录。离线夹具及对拍命令见 `llm/tests/host/test_tok_qwen35.py`。

### 未验证与局限

- 新算子没有 GPU 产物（见上），板上目前跑不了 qwen35；板上速度和 MTP 的净收益都未测。
- 裁剪草稿头只在合成模型上测过；真模型的裁剪头需要先用 Tandem 的 `make_draft_head.py` 生成。
- 只支持 1 个 MTP 块（Qwen3.5 都是 1 个），不支持 `nextn.embed_tokens`。

## 5c. qwen35 的 prompt 复用：Tandem 分叉点 checkpoint

delta 层的循环状态只存在于一个位置（上一请求的末尾），§5a 的"保留公共前缀"对它不够：新 prompt 只要在上一请求末尾之前分叉，就得从头 prefill。agent 客户端正是这样：每一步重发"规则 + 历史 + 新的屏幕/观察"，上一步的观察被换掉。Tandem 的做法（`--agent-checkpoints` / `LLAMA_CKPT_DIVERGE`）：每个请求算出与上一个 prompt 的最长公共前缀（分叉点），在那里拆开 prefill、存一份循环状态；下一个 agent 步通常至少共享这段前缀，就从这里续算。稳态下分叉点每步只后移几个 token，不再新增拷贝。

### 机制（`libs/engine/src/llm.c`：`q35_resume`、`q35_ckpt_save`、`q35_ckpt_restore`）

- checkpoint：所有 delta 层的卷积状态和 delta rule 状态在前 pos 个 token 之后的拷贝；有 MTP 时另存 h_{pos−1} 和 MTP 块 KV 的覆盖范围。2B 模型每份约 20 MB，默认 4 份（`LLM_CKPT`；0 表示只用实时状态）。
- 每个请求先算 lcp：新 prompt 与 `kv_ids`（上一请求的 prompt + 输出中逐位精确的部分）的公共前缀。续算点取下面两者中较大的一个，且不超过 lcp 和 n−1：
  - 实时状态（上一请求结束时的状态）：只在它的 decode 全是单 token 步、新 prompt 又包含它跑过的全部 token 时可用，即完整续写；不用拷贝。
  - lcp 之内最新的 checkpoint：拷回实时状态。
- lcp 之后的 checkpoint 作废：那些位置的 token 被新 prompt 改写了，以后的前缀不会再与它们匹配，留着反而会被误用。
- 这次 prefill 存两个 checkpoint，各需离前一个至少 `LLM_CKPT_MIN`（默认 32，同 Tandem）：分叉点 lcp（给下一个 agent 步），最后一个 prompt token 之前（给原样重发的 prompt）。EwokOS 的 prefill 本来就逐 token，拆开不多花一次前向，只多一次状态拷贝；Tandem 关掉的"最后 4 个 token 单独一遍"（`LLAMA_CKPT_TAIL`）在这里不存在。
- 满了淘汰最旧的；同一位置已有的 checkpoint（状态必然相同）只刷新，必要时补上 MTP 部分。
- MTP 起草时只从 MTP 块 KV 覆盖到续算点的状态续算：追赶计算关着时存下的 checkpoint 不用于 MTP 起草。
- 逐位一致：checkpoint 只在 prefill 中取，存的就是全新 prefill 在该位置的状态（同样逐 token、同样的核）；实时状态只在全是单 token 步时使用。所以输出与关闭复用时逐 token 一致，与 §5a 的约定相同。
- `LLM_KV_REUSE=0` 关闭；低层钩子（`llm_step`、`llm_pair`、`llm_triple`、`llm_batch`、`llm_mtp_logits`）清空全部 checkpoint 和实时状态。`llm_stats.prompt_cached` 与服务端的 `cached_tokens` 照常报告续算长度。

效果（Tandem 的分析）：第 k 步与第 k−1 步在"上一步的观察开始处"分叉，可用的续算点是上一请求存下的分叉点，即落后一个动作，每步重算"上一个动作 + 新动作 + 新观察"而不是整个 prompt。Tandem 论文的数据：KV 缓存的理想情况每步 428 个新 token，llama.cpp 默认 539，分叉点 checkpoint 460。

### 验证（host，已测 2026-12-05）

- 合成 qwen35（长序列 F32/量化，带 MTP）上的 `run_ckpt_checks`，`LLM_CKPT_MIN=4`，每步都核对输出与全新 prefill 一致、续算长度等于预期，共 60 项：
  - agent 第 1–4 步续算 0、0、20、24（落后一个动作）；第 4 步原样重发 39（n−1）；完整续写 47（实时状态）；`llm_step` 之后 0。
  - x → y（在 30 处分叉）→ z：z 续算 30，不会用到 x 留在 33 的过期 checkpoint。
  - MTP 覆盖：普通、普通、MTP 第 3 步 0（已有的 checkpoint 没有 MTP KV）、MTP 第 4 步 24、普通重发 39。
- 定向变异 4 个全部被抓到：过期 checkpoint 不作废、不拷回状态、忽略 MTP 覆盖、checkpoint 晚一个 token。
- 真模型（Qwen3.5-2B-MTP Q4_K_M，host sim，`LLM_CKPT_MIN=8`）四步 agent 循环：每步重发"规则 + 历史 + 新屏幕"（55/61/72/77 token），关闭与开启复用各跑一遍，四步输出逐字相同。开启时第 3、4 步从 37 续算（第 2 步与第 1 步在"规则 + History:"之后分叉，checkpoint 存在 37；第 3 步的分叉点只后移 6 个 token，不足 8，没有新 checkpoint，第 4 步仍从 37 续算，即 Tandem 的稳态行为）。第 3、4 步 prefill 从 126 s、137 s 降到 70 s、74 s（host sim 逐 token 计时，比例才有意义）。

## 6. 测试结果（全部已测，host；板端见 §4a）

| 项 | 结果 |
|---|---|
| 合成自检（7 家族 × F32/量化 × 21 检查 + 长序列 G=4 × 18，cubin+fatbin） | **312 / 0** |
| 真模型对拍：Llama-3.2-1B chat "2+2=" | "4."，20 prompt/2 gen，与 llama_llm 一致 |
| 真模型对拍：Qwen3-4B chat | "2 + 2 = 4."，18/8，与 qwen_llm 一致 |
| llama 采样（temp0.8/top-k40/seed42）/ stop "5" / 多轮 --turn | 连贯 / finish=stop / "Your name is Alice." 均正确 |
| 默认交互式 CLI（真模型，管道输入） | "4." → "Bob."（历史保持）、空行跳过、exit 退出 |
| `llm -s` 合并二进制服务 | /v1/models + chat 非流式 "4" + SSE 流式 role/content/finish/[DONE] 均正确 |
| kuda 全回归（ops/api/orin/bench/mini_llm/qwen/llama） | 全绿（28/338/163/18/23+21/57/42×2/42×2） |
| tokenizer 回归 | 59/57/22 |
| 真模型 host SIM 对拍（Qwen3-4B，step 对 double 参考，22 位置） | max_diff ≤1.7e-4，argmax/top5 全一致；chat 贪心输出 "1,2,3,4," 正确 |
| sim 后端 WHOLE_LAUNCH 索引复位（backend_sim.c，修复既有缺陷） | 修复前 argmax 孪生继承上一核 blockIdx/threadIdx 残值早退 → host 贪心恒 token 0；仅 host 受影响，GPU 无涉 |
| OpenAI 协议 battery（test_openai.sh，13 项） | **13/13**（含中文 \u 提示、stop、多轮、畸形 JSON 400、早断连存活） |
| OpenAI Python SDK 2.41.1 | models.list / chat 非流式+流式 / completions / 中文 全通 |
| prompt KV 复用自检（§5a，2026-12-05，Linux x86_64 gcc 13.3 + ASan） | 新增 28/28；全量 597 通过 / 25 失败，失败全部是 gemma4，与改动前基线（569/25）相同；ASan 无报告 |
| qwen35 + MTP 自检（§5b，2026-12-05，同上环境，ASan 与 -O2 各一遍） | 新增 228/228（合成 qwen35 F32/量化：主干、pair/triple、keep 回滚、MTP logits、MTP 草稿生成）；全量 825 通过 / 25 失败，失败仍全部是 gemma4；ASan 无报告；16 个定向变异全部被抓到。§5a 的投机用例改用 `LLM_SPEC_FORCE` 后在 host 上真的跑了投机，仍通过 |
| qwen35 对 llama.cpp（Tandem，CPU）与真模型（§5b） | 全 F32 合成模型：主干/MTP 逐位置差 ≤ 0.003（相对约 3e-5）；Qwen3.5-2B-MTP Q4_K_M：分词一致（英、中），主干 15/15、MTP 14/14 top-1 一致，差异经双精度参考确认来自 llama.cpp 的激活量化；贪心续写正确；MTP 草稿输出不变，接受率 77.8%（k=1）/ 79.2%（k=2） |
| qwen35 分叉点 checkpoint（§5c，2026-12-05，ASan 与 -O2 各一遍） | 新增 60/60；全量 885 通过 / 25 失败（仍全是 gemma4）；4 个定向变异全部被抓到；真模型四步 agent 循环输出与关闭复用逐字相同，第 3、4 步 prefill 少约 45% |

SDK 测试注意：本机 `NO_PROXY` 含 `[::1]` 会使 httpx 报 InvalidURL，需 `http_client=httpx.Client(trust_env=False)`（环境问题，非服务端）。

## 7. 构建与用法

```sh
# 板端交叉编译（产物入 system/build_aarch64/orin.nano/rootfs/bin/{llm,llm_server}）
make -C projects/llm HW=orin.nano ARCH=aarch64

# host 自检 / 协议测试
projects/llm/scripts/run_sim_selftest.sh
projects/llm/scripts/build_host_server.sh
projects/llm/scripts/test_openai.sh

# CLI（host sim 或板端同参）
llm model.gguf --cubin ops.cubin                 # 默认：交互式 chat（多轮）
llm model.gguf --cubin ops.cubin -s --port 8080  # OpenAI HTTP 服务
llm model.gguf --cubin ops.cubin --gen --prompt "..." [--ctx N --temp T --top-p P --top-k K --seed S --stop STR --prof]

# 独立服务二进制（与 llm -s 等价）
llm_server model.gguf [ops.cubin] [--port 8080] [--ctx N]
curl http://HOST:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"2+2=?"}],"stream":true}'
```

## 8. 板测状态

1. 已做：NFS（/Users/tony/work/nfs-orin）staging `llm`、gpud、cubin、Llama-3.2-1B Q4_K_M GGUF；板上 `llm --gen` 与 `--selftest`（结果见 §4a）。
2. 未完成：板上 `llm model.gguf -s --port 8080`（或独立 llm_server），host 经板 IP curl 非流式/流式/断连/重启（验证 EwokOS socket/pthread/TIME_WAIT 行为）。
3. 已做：Qwen3-4B 在当前 cubin 下换载复测（2026-11-27，长短上下文性能见 §4a）。

风险点（推断）：EwokOS accept/pthread 语义按 httpd 模式实现但未实测；SO_REUSEADDR 缺失影响服务重启；gemma 系慢路径耗时未计。

## 9. 未决事项

- 提交均未 push（等用户指示）。
- 板上固化镜像里的 gpud 早于当前 cubin 格式上限，测试时用 NFS 上同代编译的 gpud 替换；更新镜像需另行安排。
- `-s` HTTP 服务板测未完成。
- 板上 `batch==incr` 自检容差（1e-5 绝对值）对量化模型在真 GPU 上过严，待定是否放宽。
- gemma/gemma2/phi3/mistral/qwen2 仅合成自检，未用真模型验证（本机无对应 GGUF）。
- host 自检脚本与 kuda 核心/BSP 拆分后的源码树不再匹配（2026-12-05 发现，脚本未改）：`run_sim_selftest.sh`/`build_host_server.sh` 仍编译 `libs/kuda/src/*.c`，其中拆分前的 Orin 后端（`backend_ga10b.c`、`backend_orin.c`、`ga10b.c`）已编不过，kuda 自己的 Makefile 已排除它们；漏了 `libs/gguf/src/quant.c`；glibc 下 `-std=c99` 需 `-D_GNU_SOURCE`；拆分后 core-only 链接没有 cubin 镜像解析器（`kuda_sim_module_load_image` 弱回退返回 NOT_SUPPORTED），`ops.cubin` 无法加载。§6 的复用自检是把引擎的 `kuModuleLoad` 换成加载 sim 描述符 `kuda_sim_module_ops`（C 孪生核）跑的，该路径上 gemma4 两组共 25 项失败（改动前即如此）。
- qwen35（§5b）待办：四个新算子的 GPU 产物（Orin `ops.cubin` 需 nvcc；8gen3 需对应 `.comp` 着色器并重建 `ops.q8b`）和板测；Q5_K GEMV（现上传时转 F32）。host 上的真模型与 llama.cpp 对拍（§5b）、qwen35 的 prompt 复用（§5c）已做。
- qwen35 的 checkpoint 复用只在单列 prefill（`LLM_PB=1`）下启用：检查点要逐位等于 fresh prefill 的结果，而多列 step 与单列不逐位一致（selftest: `pair==incr`），按分叉点选的恢复位置也没有按列数对齐；要放开需先把检查点位置对齐到列数边界，并重建含四个新算子的 cubin 才能验证。
- 已修复（2026-12-05，host 自检时发现）：两处被 EwokOS 可读 0 页掩盖的空指针解引用。非 gemma4 架构未分配 gemma4 专用的逐层数组，`weights_upload` 却遍历它们；无 tokenizer 元数据时 `generate_ids` 先调 `tok_is_spm(NULL)` 再判断 `pl > 0`。板上读 0 页不崩，host 上段错误。
