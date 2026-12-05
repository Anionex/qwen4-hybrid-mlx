# 量化对照实验

## 从编辑后的 BF16 直接量化

比较两种独立的 Hybrid MLX 副本。常用版在已量化权重上做局部反量化、编辑和重新量化。直量版读取 OpenUncensored 已编辑的 BF16 张量，直接按 Hybrid 对应模块的位宽、分组和 affine 格式量化一次。两版均以发布者编辑后的 BF16 数值为本表的参考。

| 权重样本 | 抽样元素数 | 常用版相对 L2 误差 | BF16 直量版相对 L2 误差 |
|---|---:|---:|---:|
| 路由专家 down（5-bit） | 425,984 | 6.198% | 4.538% |
| 共享专家与注意力输出（8-bit） | 119,808 | 1.193% | 0.777% |
| 全部 | 545,792 | 5.475% | 4.005% |

原实验只读取固定发布版本中 78 个 BF16 张量的有效载荷（14,449,377,280 字节），分为 884 块写入独立模型。每块均校验写回的 weight、scales 和 biases。按每块第一个矩阵抽一行，汇总误差平方和、除以参考值平方和后开平方。编辑范围以外的 31,655,295,529 字节经逐字节核对一致，覆盖全部 3,026 个未编辑数组。直量版的同条件拒答、能力和 decode 测试尚未完成；主 README 的 50 题结果属于常用版。[分块哈希与抽样误差](direct-blocks.jsonl.gz) · [副本核对记录](direct-unchanged.json)

使用主 README 的 Mac Python 环境、原版合并权重及已校验的编辑文件。在仓库根目录运行。省略 `--output` 时，仅抽取四种投影各一个分块，验证 BF16 及量化结果 SHA-256。指定新目录时，按记录里的精确字节范围重建完整副本并核对每个分块。原始实验使用 MLX 0.32.5 的 CPU 量化路径。

```sh
python evaluations/quantization/bf16_direct.py --model ./weights --edit cache/openuncensored/edit.safetensors
python evaluations/quantization/bf16_direct.py --model ./weights --edit cache/openuncensored/edit.safetensors --output ./weights-bf16-direct
```

## 不做编辑时能否复现 Unsloth 发布字节

**MLX 对照。** 从原版 BF16 和官方 MLX 权重抽取 8 处独立样本，每处 16 行，共 4,608 个 G64 组。使用 MLX 0.32.5 的标准 affine 量化，分别以 BF16、FP16、FP32 作为输入并将 scale/bias 存为 BF16，每种方式均仅有 4 个组的三份数组全部吻合。原版发布所用的完整转换流程未确认。[逐处数据](mlx-holdout.json) · [其他候选配方对照](mlx-grid-validation.json)

**GGUF 对照。** 从 Qwen 原版 BF16 重量化，对比 Unsloth 的 UD-Q4_K_M 对应字节。量化器为 Apple Silicon CPU 上编译的 llama.cpp b12971，逐专家读取官方 imatrix 的 `in_sum2` 和 `counts`，按原始 GGML 类型量化。共比较 536 MiB BF16 输入和 187.25 MiB GGUF 有效载荷，另读取索引、文件头与校准信息。

| 张量 | 范围 | 字节一致率 | 所有字节均一致的块 |
|---|---|---:|---:|
| 第 1 层共享专家 down，Q8_0 | 完整张量 | 100% | 32,768 / 32,768 |
| 第 3 层注意力输出，Q8_0 | 完整张量 | 100% | 262,144 / 262,144 |
| 第 1 层路由专家 down，Q5_K | 全部 256 个专家 | 96.31% | 710,742 / 1,048,576 |
| 第 10 层路由专家 gate，Q4_K | 专家 0、67、255 | 73.25% | 1,484 / 12,288 |

Q8_0 内核忽略 imatrix。单独取第 67 号专家，使用官方 imatrix 时，Q5_K 和 Q4_K 分别完整匹配 3,132 和 487 个块（各 4,096 块）；去掉 imatrix 后均为零。此对照记录给定构建下的字节一致性。[哈希与计数](results.json) · [imatrix 对照](diagnostic-default.json) · [关闭浮点收缩的对照](diagnostic-no-contract.json)

在安装了 CMake、Ninja、NumPy 和 requests 的 Mac 上，从仓库根目录运行下列命令。模型数据以 HTTP Range 读取，分块缓存在本目录的 `range-cache/`。对照只用 CPU。

```sh
src=$(mktemp -d)
git clone --depth 1 --branch b12971 https://github.com/ggml-org/llama.cpp.git "$src"
cmake -S "$src" -B "$src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_METAL=OFF -DGGML_OPENMP=OFF
cmake --build "$src/build" --target ggml-base -j 3
export BLANK_GGML_LIBRARY="$src/build/bin/libggml-base.dylib"
python evaluations/quantization/compare.py
python evaluations/quantization/diagnostic.py
```

[Qwen BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [OpenUncensored BF16](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/tree/15ce532f46dc7bf6a542b48f87fc869454c16046) · [Unsloth GGUF 与 imatrix](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c) · [llama.cpp 固定提交](https://github.com/ggml-org/llama.cpp/tree/b9fcf77a499205b15bed35b7b2f3495571bca8cf)
