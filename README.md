# Qwen3 Tang Poetry Fine-Tuning

这个项目使用 `uv` 管理环境，基于 Hugging Face 数据集 [`HenryJJ/tangshi`](https://huggingface.co/datasets/HenryJJ/tangshi) 对最小可用的 `Qwen/Qwen3-0.6B` 进行 LoRA 微调，用于生成唐诗风格文本。

## 1. 初始化环境

```bash
uv sync
```

如果你在 Apple Silicon 或 CPU 上训练，速度会比较慢。更推荐在支持 CUDA 的 GPU 上运行。

## 2. 开始训练

默认会把 `train` 划分出 10% 作为验证集，并将 LoRA 权重保存到 `outputs/qwen3-tangshi-lora`。

```bash
uv run train-qwen3-poetry
```

常用参数：

```bash
uv run train-qwen3-poetry \
  --num-train-epochs 10 \
  --per-device-train-batch-size 2 \
  --gradient-accumulation-steps 8 \
  --max-length 384
```

## 3. 生成示例

```bash
uv run generate-qwen3-poetry \
  --instruction "请写一首七言绝句，主题是秋江夜泊。"
```

也可以补充输入上下文：

```bash
uv run generate-qwen3-poetry \
  --instruction "请根据给定意象写一首五言律诗。" \
  --input-text "明月、孤舟、寒江、渔火"
```

## 4. 项目结构

```text
src/qwen3_poetry_generation/train.py
src/qwen3_poetry_generation/generate.py
```

`train.py` 负责：

- 加载 `HenryJJ/tangshi`
- 将 `instruction / input / output` 组装成监督微调样本
- 使用 LoRA 训练 `Qwen/Qwen3-0.6B`

`generate.py` 负责：

- 加载基础模型和 LoRA adapter
- 按训练时相同的 prompt 模板生成诗歌
