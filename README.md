# Strata DS4.1 AC922

[Strata](https://github.com/Niko1221/Strata) 的一个 fork，基于上游 v0.2.47（`03bfd7f`）。这里记录我们在 **IBM AC922（POWER9）+ 6× Tesla V100-SXM2-16GB** 上运行 **DeepSeek V4.1 Flash 1214 Uncensored GSQ-RCO IQ2_XXS** 的配置、补丁和实测基线。

- 分支：`ac922-v0247`
- 配置与代码基线 commit：`c11f6e08918b90878d49a1310b6b09f3acf12da7`
- 基线日期：2027-01-01
- 许可证、`notices/` 和上游文档沿用上游；这不是上游官方支持组合。

## 当前配置

| 项目 | 值 |
|---|---|
| 机器 | IBM AC922, POWER9 `ppc64le`, 6× Tesla V100-SXM2-16GB（sm_70） |
| 模型 | DeepSeek V4.1 Flash 1214 Uncensored GSQ-RCO (`deepseek41`)，**IQ2_XXS**，7 片 GGUF，`pack-vision` |
| 并行 | `--tp 3 --dspark-tp 3`；`DS4_SPLIT=20,20`（两组各 20 个 trunk 层） |
| Attention | `DS4_HEAD_SPLIT=1`（TP3 组内 16/24/24 个头）；`DS4_ATTN_SPLIT=1`（split-KV sparse attention）；`DS4_AR_WIN_PEER=1` |
| DSpark | `--dspark on --dspark-conf 0.65 --dspark-block 6 --dspark-tp 3` |
| 上下文与显存 | `--max-context 524288 --mmap-experts on --ssd-cache 160 --reserve-mib 512 --prefill-chunk 3072` |
| 视觉 | `--vision on --vision-mode gpu --vision-resident` |
| 关闭的开关 | `DS4_AR_PEER`、`DS4_AR_F16`、`DS4_PROF`、`DS4_PROF_SPEC`、`DS4_PROF_MOE`、`DS4_PROF_SYNC`、`DS4_STREAM=0`、`DS4_LANE_SKIP` 均未设置 |

## 基线（2027-01-01）

同一套 6 卡、单路 stream、profiler 关闭的条件下实测：

| 测试 | 结果 |
|---|---|
| 短热 decode，30 次 | 中位 **56.85 tok/s**，均值 56.75；`verify_ms` 中位 22.72 |
| prefill，296-token prompt | 冷启动中位 **967.55 ms / 305.9 tok/s**；热身后中位 **713.65 ms / 414.8 tok/s** |
| prefill，30,000 字符 prompt（约 17.1K tokens），5 条新 prompt | 中位 **12,347 ms / 1,388.8 tok/s**（均值 12,381 ms / 1,385.3 tok/s） |
| 缓存 decode，30,000 字符 prompt（约 17.1K tokens），6 个 seed × 128 token | 中位 **51.55 tok/s**；draft 接受数中位 37.5 |

绝对数值会随频率、温度和后台负载波动；这里记录的是当天默认配置的参考基线。测量方法见 [docs/AC922.md](docs/AC922.md)。

## 这个分支改了什么

- 三路 TP3 的 attention head split：`DS4_HEAD_SPLIT=1`，默认 16/24/24；`DS4_HEAD_SPLIT="a,b,c;..."` 可显式指定。
- 短 verify window 的 split-KV sparse attention：`DS4_ATTN_SPLIT=1`。
- DSpark 的 TP3：`--dspark-tp 3`。
- POWER9 CPU lane 的 IQ / MXFP4 行核、lane flow / wave 及相关量化路径。
- spec tree、terminal server 和测试文件的配套改动。

## 快速复现

```bash
git clone https://github.com/Zhaodindin/Strata-DS4.1-AC922.git
cd Strata-DS4.1-AC922
git checkout ac922-v0247

cmake -S engine/src/dsv41 -B build-ac922 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc \
  -DCMAKE_CXX_COMPILER=/opt/rh/gcc-toolset-13/root/usr/bin/c++ \
  -DCMAKE_CUDA_HOST_COMPILER=/opt/rh/gcc-toolset-13/root/usr/bin/g++ \
  -DCMAKE_CXX_FLAGS='-mcpu=power9 -maltivec -mvsx' \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_BUILD_TESTS=OFF
cmake --build build-ac922 -j16
```

然后编辑 [docs/ac922-config.example.json](docs/ac922-config.example.json)，把 `exe`、模型、tokenizer、日志和 `STRATA_DS4_SLOT_DIR` 换成机器上的路径。这个示例已经带上了当前基线用的关键环境变量（`DS4_SPLIT=20,20`、`DS4_HEAD_SPLIT=1`、`DS4_ATTN_SPLIT=1`、`DS4_AR_WIN_PEER=1` 等）。用上游的 terminal server 启动，不要直接把 `--serve` 当 HTTP 服务：

```bash
cd terminal
numactl --membind=0,8 -- env PYTHONPATH="$PWD" \
  /path/to/venv/bin/python -m serve.server \
  --engine strata --config ../docs/ac922-config.example.json --port 18080
```

完整说明见 [docs/AC922.md](docs/AC922.md)。

## 没有保留的方向

`DS4_SPLIT=19,21` 和 `18,22` 都没有跑赢 20,20；关掉 CPU lane（`DS4_LANE_SKIP`）只省约 1.3 ms；关掉 PCIe 流式（`DS4_STREAM=0`）没有变快；CUDA event 细拆和同步 profiler 在线上试跑会卡住。默认配置因此保持 `20,20` + `ATTN_SPLIT`，profiler 全部关闭。

## 参考与鸣谢

这个分支受这些公开仓库和作者的帮助：

- [Niko1221/Strata](https://github.com/Niko1221/Strata)：上游引擎，本 fork 基于 v0.2.47。
- [chaomengnan/strata-dsf-ac922](https://github.com/chaomengnan/strata-dsf-ac922)：早期 AC922 fork；本分支参考并移植了部分 POWER9 IQ / MXFP4 行核和 ticket flow 调度。
- [Ivyceon 的 POWER9 Strata 优化笔记](https://github.com/Ivyceon/DeepSeek-V4.1-Flash-1214-on-6-V100-IBM-AC922-POWER9-Strata-engine-optimization-notes)：POWER9 VSX 量化行核与 6×V100/AC922 实测数据。
- [eelgaev/Strata-AC922](https://github.com/eelgaev/Strata-AC922)：AC922 上 Strata 的早期移植、限制和部署记录。
- [mw00/project-maya](https://github.com/mw00/project-maya)：AC922 上的内存 / NUMA 经验；其部分代码已经在上游，声明沿用上游。
- [penink-WH/lapilli-ppc64le-power9](https://github.com/penink-WH/lapilli-ppc64le-power9)：6×V100 / POWER9 的构建与量化参考。
- 模型：[AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF) 的 **IQ2_XXS** 七片。

许可证与声明以各仓库和本仓库的 `LICENSE` / `notices/` 为准。
