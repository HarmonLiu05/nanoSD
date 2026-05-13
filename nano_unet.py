import math
from typing import Optional, Sequence

import torch
from torch import nn
import torch.nn.functional as F


# 这个文件是教学版 nano conditional U-Net。
#
# 它不是 Stable Diffusion v1.5 原版 U-Net 的完整复刻。原版 U-Net 里有大量
# ResNet block、cross-attention、不同分辨率的 attention block 和工程优化，结构会复杂很多。
#
# 这里保留扩散模型训练最关键的骨架：
#
#   noisy_latents + timesteps + text_embeddings -> pred_noise
#
# 也就是：
#   1. 输入 VAE latent 空间里的带噪图像表示 noisy_latents。
#   2. 输入扩散时间步 timesteps，让网络知道当前噪声强度。
#   3. 输入 CLIP text encoder 的 text_embeddings，让网络知道文本条件。
#   4. 输出 pred_noise，形状必须和 noisy_latents 一样。
#
# 训练时的目标是：
#
#   loss = mse(pred_noise, true_noise)
#
# 这个版本保留 U-Net 核心：卷积残差块、下采样、上采样、skip connection、timestep 条件，
# 并加入教学版 SpatialTransformer，让图像特征可以通过 cross-attention 关注 CLIP 文本 token。
# 如果你能看懂这个文件，基本就能理解“带注意力的条件扩散 U-Net 在训练时到底学什么”。


def count_trainable_parameters(module: nn.Module) -> int:
    """统计一个模型里需要训练的参数量。

    这里会跳过 requires_grad=False 的参数。我们的项目里 VAE 和 CLIP 都被冻结，
    只有 NanoConditionalUNet 的参数需要训练。
    """
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def _group_count(channels: int, max_groups: int = 8) -> int:
    """给 GroupNorm 选择一个能整除通道数的 groups。

    GroupNorm(num_groups, num_channels) 要求 num_channels 能被 num_groups 整除。
    例如 channels=32 时可以用 8 组，每组 4 个通道。
    如果 channels 比较小或者不能被 8 整除，就往下找一个可用的组数。
    """
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """把整数 timestep 编码成连续向量。

    参数:
        timesteps: shape [batch]，例如 [13, 999]。
        dim: 输出向量维度，例如 64 或 128。

    返回:
        embedding: shape [batch, dim]。

    为什么需要它:
        扩散模型每一步的噪声强度不同。U-Net 不能只看 noisy_latents，
        还必须知道“现在是第几个扩散时间步”。sin/cos embedding 是常见做法，
        Transformer 位置编码也用类似思想。
    """
    if timesteps.ndim != 1:
        timesteps = timesteps.reshape(-1)

    # 一半维度放 sin，一半维度放 cos。
    half = dim // 2

    # 构造一组从高频到低频的频率。不同频率能让网络区分不同 timestep。
    exponent = -math.log(10000.0) * torch.arange(
        half,
        device=timesteps.device,
        dtype=torch.float32,
    )
    exponent = exponent / max(half - 1, 1)
    frequencies = torch.exp(exponent)

    # timesteps[:, None]: [batch, 1]
    # frequencies[None, :]: [1, half]
    # args: [batch, half]
    args = timesteps.float()[:, None] * frequencies[None, :]
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    # 如果 dim 是奇数，sin+cos 拼出来会少 1 维，这里补 0。
    if dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class ResnetBlock2D(nn.Module):
    """接近工业 U-Net 命名和结构的二维 ResNet 块。

    输入:
        x: shape [batch, in_channels, height, width]
        temb: shape [batch, temb_channels]，只包含 timestep 条件

    输出:
        shape [batch, out_channels, height, width]

    ResBlock 的基本结构:

        x -> norm -> SiLU -> conv -> 加 timestep embedding -> norm -> SiLU -> conv -> + skip

    文本条件不进入这个 ResNet 块；文本 token 只通过 SpatialTransformer 的 cross-attention 注入。
    """

    def __init__(self, in_channels: int, out_channels: int, temb_channels: int):
        super().__init__()

        # 第一段: 对输入特征做归一化，再用 3x3 卷积改变通道数。
        self.norm1 = nn.GroupNorm(_group_count(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # timestep embedding 只投影成 out_channels，然后以加法注入到空间特征。
        self.time_emb_proj = nn.Linear(temb_channels, out_channels)

        # 第二段: 对注入 timestep 后的特征继续归一化和卷积。
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # 残差连接要求 residual 和 h 的通道数一致。
        # 如果 in_channels != out_channels，就用 1x1 卷积调整通道数。
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        # residual 是跳连分支。最后输出 h + residual，能让深层网络更容易训练。
        residual = self.skip(x)

        # 主分支第一段卷积。
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        # timestep embedding 原本是 [batch, channels]，扩展成 [batch, channels, 1, 1] 后加到特征图上。
        temb = self.time_emb_proj(F.silu(temb))
        h = h + temb[:, :, None, None]

        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        return h + residual


class Downsample(nn.Module):
    """把特征图宽高缩小一半。

    输入 shape:
        [batch, channels, height, width]

    输出 shape:
        [batch, channels, height / 2, width / 2]

    这里用 stride=2 的卷积完成下采样。
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """把特征图宽高放大一倍。

    输入 shape:
        [batch, in_channels, height, width]

    输出 shape:
        [batch, out_channels, height * 2, width * 2]

    这里先用最近邻插值放大，再用 3x3 卷积调整通道。
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class MultiHeadAttention(nn.Module):
    """最小可读版多头注意力。

    输入 hidden_states 是图像 token，shape 为 [batch, image_tokens, channels]。
    当 context=None 时，它是 self-attention；当 context=text_embeddings 时，它是 cross-attention。

    这里刻意不做 attention processor、FlashAttention、KV cache、LoRA 等底层工程优化，
    只保留 Q/K/V 投影、缩放点积、softmax、输出投影这条核心路径。
    """

    def __init__(
        self,
        query_dim: int,
        context_dim: Optional[int] = None,
        num_heads: int = 4,
        head_dim: int = 32,
    ):
        super().__init__()
        if num_heads < 1:
            raise ValueError("num_heads must be at least 1")
        if head_dim < 1:
            raise ValueError("head_dim must be at least 1")

        self.query_dim = query_dim
        self.context_dim = context_dim or query_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.scale = head_dim**-0.5

        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(self.context_dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(self.context_dim, self.inner_dim, bias=False)
        self.to_out = nn.Linear(self.inner_dim, query_dim)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = tensor.shape
        tensor = tensor.view(batch, tokens, self.num_heads, self.head_dim)
        return tensor.transpose(1, 2)

    def _merge_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, _, tokens, _ = tensor.shape
        tensor = tensor.transpose(1, 2).contiguous()
        return tensor.view(batch, tokens, self.inner_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [batch, tokens, channels]")

        context = hidden_states if context is None else context
        if context.ndim != 3:
            raise ValueError("context must have shape [batch, tokens, channels]")
        if context.shape[0] != hidden_states.shape[0]:
            raise ValueError("context batch size must match hidden_states batch size")

        query = self._split_heads(self.to_q(hidden_states))
        key = self._split_heads(self.to_k(context))
        value = self._split_heads(self.to_v(context))

        attention_scores = torch.matmul(query, key.transpose(-1, -2)) * self.scale

        if attention_mask is not None:
            if attention_mask.ndim != 2:
                raise ValueError("attention_mask must have shape [batch, context_tokens]")
            if attention_mask.shape != context.shape[:2]:
                raise ValueError(
                    f"attention_mask shape {tuple(attention_mask.shape)} does not match context tokens "
                    f"{tuple(context.shape[:2])}"
                )
            # mask 中 1 表示可关注 token，0 表示 padding/忽略 token。
            valid_tokens = attention_mask.to(device=hidden_states.device, dtype=torch.bool)
            attention_scores = attention_scores.masked_fill(~valid_tokens[:, None, None, :], -10000.0)

        attention_probs = torch.softmax(attention_scores.float(), dim=-1).to(dtype=query.dtype)
        hidden_states = torch.matmul(attention_probs, value)
        hidden_states = self._merge_heads(hidden_states)
        return self.to_out(hidden_states)


class FeedForward(nn.Module):
    """Transformer 里的逐 token MLP，用来在注意力之后继续混合通道信息。"""

    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.SiLU(),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.net(hidden_states)


class BasicTransformerBlock(nn.Module):
    """教学版 Transformer block：self-attention -> cross-attention -> feed-forward。

    Stable Diffusion 的 U-Net 会把空间特征展平成 token，再用这种结构让图像 token
    先互相通信，再去关注文本 token。这里保留这个核心顺序，但不引入复杂工程层。
    """

    def __init__(self, dim: int, text_dim: int, num_heads: int, head_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attention = MultiHeadAttention(dim, num_heads=num_heads, head_dim=head_dim)

        self.norm2 = nn.LayerNorm(dim)
        self.cross_attention = MultiHeadAttention(
            dim,
            context_dim=text_dim,
            num_heads=num_heads,
            head_dim=head_dim,
        )

        self.norm3 = nn.LayerNorm(dim)
        self.feed_forward = FeedForward(dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        text_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attention(self.norm1(hidden_states))
        hidden_states = hidden_states + self.cross_attention(
            self.norm2(hidden_states),
            context=text_embeddings,
            attention_mask=attention_mask,
        )
        hidden_states = hidden_states + self.feed_forward(self.norm3(hidden_states))
        return hidden_states


class SpatialTransformer(nn.Module):
    """把二维特征图接入 Transformer attention。

    输入输出都是 [batch, channels, height, width]，因此它可以直接插进 U-Net 的卷积路径。
    内部会临时展平成 [batch, height * width, channels]，做完注意力后再还原回特征图。
    """

    def __init__(
        self,
        channels: int,
        text_dim: int,
        num_heads: int,
        head_dim: int,
        depth: int = 1,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")

        inner_dim = num_heads * head_dim
        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.proj_in = nn.Conv2d(channels, inner_dim, kernel_size=1)
        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    dim=inner_dim,
                    text_dim=text_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                )
                for _ in range(depth)
            ]
        )
        self.proj_out = nn.Conv2d(inner_dim, channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        text_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        batch, _, height, width = x.shape

        h = self.norm(x)
        h = self.proj_in(h)
        channels = h.shape[1]

        h = h.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
        text_embeddings = text_embeddings.to(device=h.device, dtype=h.dtype)
        for block in self.transformer_blocks:
            h = block(h, text_embeddings=text_embeddings, attention_mask=attention_mask)

        h = h.reshape(batch, height, width, channels).permute(0, 3, 1, 2).contiguous()
        h = self.proj_out(h)
        return h + residual


class NoAttention(nn.Module):
    """占位模块：让 forward 里可以统一调用 attention block。"""

    def forward(
        self,
        x: torch.Tensor,
        text_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return x


class NanoConditionalUNet(nn.Module):
    """在 latent 空间预测噪声的迷你条件 U-Net。

    最常见输入 shape:
        noisy_latents:    [batch, 4, 32, 32]      # 256x256 图片经过 VAE 后
        timesteps:        [batch]
        text_embeddings:  [batch, 77, 768]       # SD v1.5 CLIP text encoder 输出

    输出 shape:
        pred_noise:       [batch, 4, 32, 32]

    这个类做的事情:
        1. 把 timestep 编码成 time condition。
        2. 用 timestep condition 调制 ResnetBlock2D。
        3. 在指定分辨率层用 SpatialTransformer 做 token-level text cross-attention。
        4. 下采样提取全局结构，上采样恢复分辨率，并通过 skip connection 保留细节。

    这仍然是 nano 版本：没有 Diffusers 的 attention processor、LoRA、gradient checkpointing、
    FreeU 或切片注意力，只保留带注意力条件 U-Net 的主干结构。
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        base_channels: int = 32,
        text_dim: int = 768,
        time_dim: int = 128,
        channel_mults: Sequence[int] = (1, 2, 4),
        num_res_blocks: int = 1,
        attention_levels: Optional[Sequence[int]] = None,
        attention_heads: int = 4,
        attention_head_dim: int = 32,
        transformer_depth: int = 1,
    ):
        super().__init__()

        # channel_mults 控制每个 U-Net 分辨率层级的通道数。
        # 例如 base_channels=32, channel_mults=(1, 2, 4)，则 channels=[32, 64, 128]。
        # 这比 SD v1.5 原版小很多，适合 6GB 显存学习。
        if not channel_mults:
            raise ValueError("channel_mults must contain at least one value")
        if num_res_blocks < 1:
            raise ValueError("num_res_blocks must be at least 1")
        if attention_heads < 1:
            raise ValueError("attention_heads must be at least 1")
        if attention_head_dim < 1:
            raise ValueError("attention_head_dim must be at least 1")
        if transformer_depth < 1:
            raise ValueError("transformer_depth must be at least 1")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.text_dim = text_dim
        self.time_dim = time_dim
        self.channel_mults = tuple(channel_mults)
        self.attention_heads = attention_heads
        self.attention_head_dim = attention_head_dim
        self.transformer_depth = transformer_depth

        # ResnetBlock2D 只接收 timestep embedding；文本条件由 SpatialTransformer 的 cross-attention 处理。
        temb_channels = time_dim
        channels = [base_channels * mult for mult in self.channel_mults]
        if attention_levels is None:
            # 默认跳过最高分辨率 level 0，只在较低分辨率做注意力，显存更友好也更接近 SD U-Net 的直觉。
            attention_levels = tuple(range(1, len(channels)))
        self.attention_levels = tuple(attention_levels)
        invalid_levels = [
            level for level in self.attention_levels if level < 0 or level >= len(channels)
        ]
        if invalid_levels:
            raise ValueError(
                f"attention_levels contains invalid level(s) {invalid_levels}; "
                f"valid range is 0 to {len(channels) - 1}"
            )
        attention_level_set = set(self.attention_levels)

        # timestep embedding 先由 sinusoidal_timestep_embedding 得到 [batch, time_dim]，
        # 再经过 MLP 变成可学习的 time condition。
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, temb_channels),
        )

        # 把 VAE latent 的 4 个通道映射到 U-Net 的第一层通道数。
        self.input_conv = nn.Conv2d(in_channels, channels[0], kernel_size=3, padding=1)

        # 下采样路径，也叫 encoder path。
        # 每个 level:
        #   ResBlock(s) -> 保存 skip -> 如果不是最后一级则 Downsample
        #
        # 对 32x32 latent，channels=[32,64,128] 时，大致是：
        #   32x32, 32ch -> 16x16, 64ch -> 8x8, 128ch
        self.down_blocks = nn.ModuleList()
        self.down_attentions = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        current_channels = channels[0]
        for level, out_ch in enumerate(channels):
            blocks = []
            for block_idx in range(num_res_blocks):
                block_in = current_channels if block_idx == 0 else out_ch
                blocks.append(ResnetBlock2D(block_in, out_ch, temb_channels))
            self.down_blocks.append(nn.ModuleList(blocks))
            self.down_attentions.append(
                self._make_attention_block(
                    level=level,
                    channels=out_ch,
                    text_dim=text_dim,
                    attention_level_set=attention_level_set,
                    attention_heads=attention_heads,
                    attention_head_dim=attention_head_dim,
                    transformer_depth=transformer_depth,
                )
            )
            current_channels = out_ch
            if level != len(channels) - 1:
                self.downsamplers.append(Downsample(current_channels))

        # bottleneck，中间最小分辨率处的处理层。
        # 这里使用 ResBlock -> Attention -> ResBlock，和 SD U-Net 的中间块思路一致。
        self.mid_block1 = ResnetBlock2D(channels[-1], channels[-1], temb_channels)
        self.mid_attention = SpatialTransformer(
            channels=channels[-1],
            text_dim=text_dim,
            num_heads=attention_heads,
            head_dim=attention_head_dim,
            depth=transformer_depth,
        )
        self.mid_block2 = ResnetBlock2D(channels[-1], channels[-1], temb_channels)

        # 上采样路径，也叫 decoder path。
        # 它会从 bottleneck 开始逐步放大分辨率。
        # 每一级都会 concat 对应的 skip connection，所以第一个 ResBlock 的输入通道数
        # 是 current_channels + skip_ch。
        self.up_blocks = nn.ModuleList()
        self.up_attentions = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        reversed_channels = list(reversed(channels))
        current_channels = reversed_channels[0]
        for level, skip_ch in enumerate(reversed_channels):
            original_level = len(channels) - 1 - level
            blocks = []
            block_in = current_channels + skip_ch
            for block_idx in range(num_res_blocks):
                in_ch = block_in if block_idx == 0 else skip_ch
                blocks.append(ResnetBlock2D(in_ch, skip_ch, temb_channels))
            self.up_blocks.append(nn.ModuleList(blocks))
            self.up_attentions.append(
                self._make_attention_block(
                    level=original_level,
                    channels=skip_ch,
                    text_dim=text_dim,
                    attention_level_set=attention_level_set,
                    attention_heads=attention_heads,
                    attention_head_dim=attention_head_dim,
                    transformer_depth=transformer_depth,
                )
            )
            current_channels = skip_ch
            if level != len(reversed_channels) - 1:
                next_channels = reversed_channels[level + 1]
                self.upsamplers.append(Upsample(current_channels, next_channels))
                current_channels = next_channels

        # 输出头: 把最后的特征变回 out_channels。
        # 对扩散噪声预测来说，out_channels 通常等于 latent channels，也就是 4。
        self.output_norm = nn.GroupNorm(_group_count(channels[0]), channels[0])
        self.output_conv = nn.Conv2d(channels[0], out_channels, kernel_size=3, padding=1)

    @staticmethod
    def _make_attention_block(
        level: int,
        channels: int,
        text_dim: int,
        attention_level_set: set[int],
        attention_heads: int,
        attention_head_dim: int,
        transformer_depth: int,
    ) -> nn.Module:
        """按分辨率层级决定是否插入 SpatialTransformer。"""
        if level not in attention_level_set:
            return NoAttention()
        return SpatialTransformer(
            channels=channels,
            text_dim=text_dim,
            num_heads=attention_heads,
            head_dim=attention_head_dim,
            depth=transformer_depth,
        )

    def _conditioning(
        self,
        timesteps: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """生成 ResnetBlock2D 使用的 timestep 条件。

        返回:
            temb: [batch, time_dim]

        文本条件不在这里处理，只通过 SpatialTransformer 的 cross-attention 进入模型。
        """
        # timestep: [batch] -> sinusoidal embedding: [batch, time_dim]
        time_embedding = sinusoidal_timestep_embedding(timesteps, self.time_dim)
        time_embedding = time_embedding.to(dtype=dtype)
        return self.time_mlp(time_embedding)

    def forward(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        text_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """预测噪声。

        输入:
            noisy_latents:
                [batch, 4, height, width]。这是加噪后的 VAE latent。
            timesteps:
                [batch]。每个样本对应的扩散时间步。
            text_embeddings:
                [batch, tokens, hidden]。CLIP text encoder 输出，只用于 cross-attention。
            attention_mask:
                [batch, tokens]。可选，用来忽略 padding token。

        输出:
            pred_noise:
                [batch, 4, height, width]。预测加入 noisy_latents 的噪声。
        """
        if noisy_latents.ndim != 4:
            raise ValueError("noisy_latents must have shape [batch, channels, height, width]")
        if noisy_latents.shape[1] != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} latent channels, got {noisy_latents.shape[1]}"
            )

        # 确保 timestep 和文本张量在同一个设备上。
        timesteps = timesteps.to(device=noisy_latents.device)
        text_embeddings = text_embeddings.to(device=noisy_latents.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=noisy_latents.device)

        # temb: [batch, time_dim]，只包含 timestep 信息，传给所有 ResnetBlock2D。
        temb = self._conditioning(
            timesteps,
            noisy_latents.dtype,
        )

        # 入口卷积:
        #   [batch, 4, H, W] -> [batch, channels[0], H, W]
        h = self.input_conv(noisy_latents)

        # 下采样路径。
        # skips 保存每个分辨率下的特征，供上采样路径 concat 使用。
        skips = []
        for level, blocks in enumerate(self.down_blocks):
            for block in blocks:
                h = block(h, temb)
            h = self.down_attentions[level](h, text_embeddings, attention_mask)
            skips.append(h)
            if level < len(self.downsamplers):
                h = self.downsamplers[level](h)

        # bottleneck，处理最低分辨率的特征。
        h = self.mid_block1(h, temb)
        h = self.mid_attention(h, text_embeddings, attention_mask)
        h = self.mid_block2(h, temb)

        # 上采样路径。
        # 每一级拿出一个 skip，与当前 h 在 channel 维度拼接。
        # torch.cat(..., dim=1) 表示拼通道，不拼 batch 或空间尺寸。
        for level, blocks in enumerate(self.up_blocks):
            skip = skips.pop()

            # 如果因为输入尺寸不是 2 的整数倍导致空间尺寸对不上，
            # 用 nearest 插值强制对齐 skip 的 height/width。
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = torch.cat([h, skip], dim=1)

            for block in blocks:
                h = block(h, temb)
            h = self.up_attentions[level](h, text_embeddings, attention_mask)
            if level < len(self.upsamplers):
                h = self.upsamplers[level](h)

        # 输出头。最终必须回到 [batch, out_channels, H, W]。
        # 在本项目里 out_channels=4，所以 pred_noise 和 noisy_latents 同形状。
        h = self.output_norm(h)
        h = F.silu(h)
        return self.output_conv(h)
