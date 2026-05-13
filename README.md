# nanoSD1.5

一个用于学习 Stable Diffusion v1.5 训练流程的最小化条件 U-Net 项目。项目冻结 SD v1.5 的 VAE 和 CLIP text encoder，只训练自定义的 `NanoConditionalUNet`，在本地 833 张 Pokemon caption 数据上做小规模文本条件图像生成实验。

## 效果展示

训练过程中的采样结果示例：

![Training sample](assets/training-sample.gif)

原图与模型生成图对比：

![Original vs generated comparison](assets/inference-compare.png)

## 项目特点

- 使用 `diffusers` 加载 SD v1.5 的 VAE、CLIP tokenizer 和 CLIP text encoder。
- 冻结 VAE 与文本编码器，只训练一个教学版条件 U-Net。
- U-Net 输入输出保持 SD latent 形状：`[batch, 4, height, width]`。
- 支持 timestep embedding、ResNet block、down/up sample、skip connection。
- 在较低分辨率层和 bottleneck 中加入 `SpatialTransformer`，通过 cross-attention 注入文本条件。
- 训练前会预计算图像 latent 和文本 embedding，减少训练循环中的重复编码开销。
- 支持 checkpoint、resume、定期采样和训练结束采样。

## 目录结构

```text
.
|-- README.md
|-- nano_unet.py
|-- train_pokemon.py
|-- requirements.txt
|-- environment.yml
|-- assets/
|   |-- training-sample.gif
|   `-- inference-compare.png
`-- data/
    `-- hf_pokemon_captions_833/
        |-- metadata.jsonl
        |-- captions.txt
        |-- dataset_info.json
        `-- images/
```

## 环境准备

推荐使用 Conda，项目的 `environment.yml` 已包含 PyTorch CUDA 12.1 和训练所需 Python 包。

```bash
conda env create -f environment.yml
conda activate nano-sd
```

也可以在已有 Python 3.10 环境中安装依赖：

```bash
pip install -r requirements.txt
```

如果首次使用 `stable-diffusion-v1-5/stable-diffusion-v1-5`，可能需要先登录 Hugging Face，并确认你有对应模型的访问权限：

```bash
huggingface-cli login
```

## 数据集

默认数据目录是：

```text
data/hf_pokemon_captions_833
```

数据集格式为 `metadata.jsonl + images/*.jpg`。每一行 metadata 包含图片路径和文本描述，例如：

```json
{"file_name": "images/0000.jpg", "text": "a drawing of a green pokemon with red eyes"}
```

脚本默认读取最多 833 张图片，并将图像 resize 到 `128x128` 后送入 SD VAE 编码为 latent。

## 快速开始

使用默认配置训练：

```bash
python train_pokemon.py
```

更常用的是先跑一个较短的实验：

```bash
python train_pokemon.py --train-steps 1000 --batch-size 8 --sample-every 200 --sample-after
```

从已有 checkpoint 继续训练：

```bash
python train_pokemon.py --resume --train-steps 8000 --sample-after
```

只想用 CPU 跑通流程可以加 `--cpu`，但训练会明显更慢：

```bash
python train_pokemon.py --cpu --train-steps 20 --batch-size 2 --sample-after
```

## 默认输出

训练脚本默认会写入：

```text
outputs/pokemon833_script-test/
checkpoints/pokemon833_attention_unet-test.pt
```

采样图片命名为：

```text
sample_step000500.png
sample_step001000.png
...
```

checkpoint 中保存了：

- 当前训练步数
- U-Net 权重
- optimizer 状态
- loss history
- 模型结构配置
- 训练配置

## 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model-id` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | 用于加载 tokenizer、CLIP text encoder 和 VAE |
| `--dataset-dir` | `data/hf_pokemon_captions_833` | 本地图文数据集路径 |
| `--output-dir` | `outputs/pokemon833_script-test` | 采样图片输出目录 |
| `--checkpoint-path` | `checkpoints/pokemon833_attention_unet-test.pt` | checkpoint 保存路径 |
| `--num-images` | `833` | 使用的数据条数上限 |
| `--image-size` | `128` | 输入图像尺寸 |
| `--batch-size` | `32` | 训练 batch size |
| `--base-channels` | `64` | U-Net 基础通道数 |
| `--attention-levels` | `auto` | attention 层级，支持 `auto`、`none`、`1,2` |
| `--train-steps` | `8000` | step 模式下的训练步数 |
| `--epochs` | `None` | 设置后按完整 epoch 训练，并覆盖 `--train-steps` |
| `--learning-rate` | `1e-4` | AdamW 学习率 |
| `--condition-dropout-prob` | `0.1` | 文本条件 dropout 概率 |
| `--sample-every` | `500` | 每隔多少步采样一次 |
| `--inference-steps` | `50` | DDIM 采样步数 |
| `--prompt` | `a drawing of a green pokemon with red eyes` | 采样提示词 |
| `--resume` | `False` | 从 checkpoint 继续训练 |
| `--sample-after` | `False` | 训练结束后额外采样一次 |
| `--cpu` | `False` | 强制使用 CPU |

## 训练流程

1. 读取本地图文数据集。
2. 加载并冻结 SD v1.5 的 CLIP text encoder 和 VAE。
3. 预计算每张图的 VAE latent、文本 embedding 和 attention mask。
4. 初始化 `NanoConditionalUNet`。
5. 随机采样训练 batch，向 latent 加噪。
6. U-Net 根据 noisy latent、timestep 和文本条件预测噪声。
7. 使用 MSE loss 拟合真实噪声。
8. 按配置保存 checkpoint，并用 DDIM scheduler 生成采样图。

## 模型结构

`nano_unet.py` 中的 `NanoConditionalUNet` 是教学版实现，重点保留扩散 U-Net 的核心路径：

```text
noisy_latents + timesteps + text_embeddings -> pred_noise
```

主要模块包括：

- `ResnetBlock2D`：卷积残差块，接收 timestep 条件。
- `MultiHeadAttention`：最小可读版多头注意力。
- `BasicTransformerBlock`：self-attention、cross-attention、feed-forward。
- `SpatialTransformer`：把图像特征展平成 token，再与 CLIP 文本 token 做 cross-attention。
- `NanoConditionalUNet`：encoder、bottleneck、decoder 和 skip connection。

这个实现不是完整复刻 Stable Diffusion v1.5 的生产级 U-Net，而是面向学习和实验的可读版本。

## 显存建议

如果显存不足，可以优先尝试：

```bash
python train_pokemon.py --batch-size 4 --base-channels 32 --attention-levels none
```

还可以降低采样频率，减少训练中额外推理开销：

```bash
python train_pokemon.py --sample-every 0
```

## 注意事项

- 当前项目的采样逻辑集成在 `train_pokemon.py` 中，暂未提供独立推理脚本。
- `--resume` 需要 checkpoint 的模型结构配置与当前命令参数兼容。
- `nano_unet.py` 里保留了大量中文教学注释，适合配合代码逐段阅读。
- 对比图中的生成结果来自小模型和小数据训练，重点展示训练趋势，不代表完整 SD v1.5 的生成质量。
