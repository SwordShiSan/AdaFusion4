import torch
import torch.nn as nn
import torch.nn.functional as F

import math
from einops import rearrange
from einops.layers.torch import Rearrange
from torch.distributions.normal import Normal
from typing import Optional, List, Tuple

from .ModuleUtils import LayerNorm


def get_active_up_mask(H: int, W: int, input_mask: torch.Tensor):
    """
    Args:
        H, W: target feature spatial size
        input_mask: (B, 1, ORI_H, ORI_W), 1=active, 0=masked
        C: channel number

    Returns:
        active_mask: (B, 1, H, W)
    """
    B, _, ori_h, ori_w = input_mask.shape

    assert H % ori_h == 0 and W % ori_w == 0, \
        f"Mask size ({ori_h}, {ori_w}) cannot be aligned to feature size ({H}, {W})"

    h_repeat = H // ori_h
    w_repeat = W // ori_w

    active_mask = (
        input_mask
        .repeat_interleave(h_repeat, dim=2)
        .repeat_interleave(w_repeat, dim=3)
    )

    return active_mask


def get_active_down_mask(H: int, W: int, input_mask: torch.Tensor):
    """
    Args:
        H, W: target feature spatial size
        input_mask: (B, 1, ORI_H, ORI_W), 1=active, 0=masked
        C: channel number

    Returns:
        active_mask: (B, 1, H, W)
    """
    B, _, ori_h, ori_w = input_mask.shape

    assert ori_h % H == 0 and ori_w % W == 0, \
        f"Encoder mask downsample mismatch: input ({ori_h},{ori_w}) -> feature ({H},{W})"

    stride_h = ori_h // H
    stride_w = ori_w // W

    # unfold into patches, shape: (B, 1, H, W, stride_h, stride_w)
    mask_patches = input_mask.view(B, 1, H, stride_h, W, stride_w)

    # AND rule: feature is active iff all pixels are active
    active_mask = mask_patches.amin(dim=(-1, -3))

    return active_mask


def get_active_mask(H: int, W: int, input_mask: torch.Tensor, active_type="down"):
    """
    Args:
        H, W: target feature spatial size
        input_mask: (B, 1, ORI_H, ORI_W), 1=active, 0=masked
        C: channel number
        active_type: 'active' or 'down'

    Returns:
        active_mask: (B, 1, H, W)
    """
    if active_type == "active":
        return get_active_up_mask(H, W, input_mask)
    elif active_type == "down":
        return get_active_down_mask(H, W, input_mask)


class SparseDispatcher(object):
    def __init__(self, num_experts, gates):
        """Create a SparseDispatcher."""

        self._gates = gates
        self._num_experts = num_experts
        # sort experts
        sorted_experts, index_sorted_experts = torch.nonzero(gates).sort(0)
        # drop indices
        _, self._expert_index = sorted_experts.split(1, dim=1)
        # get according batch index for each expert
        self._batch_index = torch.nonzero(gates)[index_sorted_experts[:, 1], 0]
        # calculate num samples that each expert gets
        self._part_sizes = (gates > 0).sum(0).tolist()
        # expand gates to match with self._batch_index
        gates_exp = gates[self._batch_index.flatten()]
        self._nonzero_gates = torch.gather(gates_exp, 1, self._expert_index)

    def dispatch(self, inp):
        """Create one input Tensor for each expert.
        The `Tensor` for a expert `i` contains the slices of `inp` corresponding
        to the batch elements `b` where `gates[b, i] > 0`.
        """

        # assigns samples to experts whose gate is nonzero

        # expand according to batch index so we can just split by _part_sizes
        inp_exp = inp[self._batch_index].squeeze(1)
        return torch.split(inp_exp, self._part_sizes, dim=0)

    def combine(self, expert_out, multiply_by_gates=True):
        """Sum together the expert output, weighted by the gates.
        The slice corresponding to a particular batch element `b` is computed
        as the sum over all experts `i` of the expert output, weighted by the
        corresponding gate values.  If `multiply_by_gates` is set to False, the
        gate values are ignored.
        """
        # apply exp to expert outputs, so we are not longer in log space
        stitched = torch.cat(expert_out, 0)

        if multiply_by_gates:
            stitched = stitched.mul(self._nonzero_gates.unsqueeze(-1).unsqueeze(-1))
        zeros = torch.zeros(self._gates.size(0), expert_out[-1].size(1), expert_out[-1].size(2), expert_out[-1].size(3), requires_grad=True,
                            device=stitched.device)
        # combine samples that have been processed by the same k experts
        combined = zeros.index_add(0, self._batch_index, stitched.float())
        return combined

    def to_spatial(self, x, x_shape):
        h, w = x_shape
        amp, phase = x.chunk(2, dim=1)
        real = amp * torch.cos(phase)
        imag = amp * torch.sin(phase)
        x = real + 1j * imag
        x = torch.fft.ifft2(x, s=(h, w), norm="backward").real
        return x

    def expert_to_gates(self):
        """Gate values corresponding to the examples in the per-expert `Tensor`s.
        """
        # split nonzero gates for each expert
        return torch.split(self._nonzero_gates, self._part_sizes, dim=0)


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        # self.conv = nn.Conv2d(
        #     n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False
        # )
        # self.downsample = nn.PixelUnshuffle(2)

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x, mask):
        x = self.body[0](x)
        x *= get_active_mask(x.shape[-2], x.shape[-1], mask)
        return self.body[1](x)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x, mask):
        x = self.proj(x)
        x *= get_active_mask(x.shape[-2], x.shape[-1], mask)
        return x


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x, mask):
        b, c, h, w = x.shape

        x = self.project_in(x)
        x = self.dwconv(x)
        x = F.gelu(x)
        x = self.project_out(x)

        # spatial mask: (B, 1->C, H, W)
        x = x * get_active_mask(h, w, mask).expand_as(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x, mask):
        b, c, h, w = x.shape

        # spatial mask: (B, 1, H, W)
        mask = get_active_mask(h, w, mask)

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        # apply mask before frequency interaction
        q = q * mask.expand_as(q)
        k = k * mask.expand_as(k)
        v = v * mask.expand_as(v)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out


## Frequency Embedding
class FrequencyEmbedding(nn.Module):
    """
    Embeds magnitude and phase features extracted from the bottleneck of the U-Net.
    """

    def __init__(self, dim):
        super(FrequencyEmbedding, self).__init__()
        self.high_conv = nn.Sequential(
            HighPassConv2d(dim, freeze=True),
            nn.GELU())

        self.mlp = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim)
        )

    def forward(self, x, mask):
        x = self.high_conv(x)

        # mask: (B, 1, ORI_H, ORI_W) -> (B C H W)
        mask = get_active_mask(x.shape[2], x.shape[3], mask).expand_as(x)

        x = x * mask
        denom = mask.sum(dim=(-2, -1))
        x = x.sum(dim=(-2, -1)) / denom

        x = self.mlp(x)
        return x


class FFTFrequencyEmbedding(nn.Module):
    """
    FFT Embeds magnitude and phase features extracted from the bottleneck of the U-Net.
    """

    def __init__(self, dim):
        super(FFTFrequencyEmbedding, self).__init__()
        self.fft_conv = nn.Sequential(
            nn.Conv2d(dim, dim * 2, kernel_size=7, stride=2, padding=3),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.mlp = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim)
        )

    @staticmethod
    def get_frequency_domain_tensor(x):
        # 获得中心移位后的FFT频域图,特征
        f = torch.fft.fft2(x, dim=(-2, -1))
        fshift = torch.fft.fftshift(f, dim=(-2, -1))
        magnitude_spectrum = torch.abs(fshift)
        magnitude_spectrum = torch.log(magnitude_spectrum + 1)
        return magnitude_spectrum

    def forward(self, x, mask):
        # mask: (B, 1, ORI_H, ORI_W) -> (B, 1, H, W)
        mask = get_active_mask(x.shape[2], x.shape[3], mask)
        x = x * mask.expand_as(x)

        x = self.fft_conv(self.get_frequency_domain_tensor(x))
        x = x.view(x.size(0), -1)
        x = self.mlp(x)
        return x


class HighPassConv2d(nn.Module):
    def __init__(self, c, freeze):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels=c,
            out_channels=c,
            kernel_size=3,
            padding=1,
            bias=False,
            groups=c
        )

        kernel = torch.tensor([[[[-1, -1, -1],
                                 [-1, 8, -1],
                                 [-1, -1, -1]]]], dtype=torch.float32)
        self.conv.weight.data = kernel.repeat(c, 1, 1, 1)

        if freeze:
            self.conv.requires_grad_ = False

    def forward(self, x):
        return self.conv(x)


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=7, stride=1, padding=7 // 2, groups=dim * 2, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x, y, mask):
        b, c, h, w = x.shape

        # spatial mask: (B, 1, H, W)
        mask = get_active_mask(h, w, mask)

        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        # apply mask before frequency interaction
        q = q * mask.expand_as(q)
        k = k * mask.expand_as(k)
        v = v * mask.expand_as(v)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out


##########################################################################
## Self-Attention in Fourier Domain
class FFTAttention(nn.Module):
    def __init__(self, dim: int, **kwargs):
        super(FFTAttention, self).__init__()

        self.patch_size = kwargs["patch_size"]

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=False)
        self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=7, stride=1, padding=7 // 2, groups=dim * 2)
        self.norm = LayerNorm(dim, "WithBias")
        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1, padding=0)

    def pad_and_rearrange(self, x):
        b, c, h, w = x.shape

        pad_h = (self.patch_size - (h % self.patch_size)) % self.patch_size
        pad_w = (self.patch_size - (w % self.patch_size)) % self.patch_size
        x = F.pad(x, (0, pad_w, 0, pad_h), mode='constant', value=0)
        x = rearrange(x, 'b c (h p1) (w p2) -> b c h w p1 p2', p1=self.patch_size, p2=self.patch_size)
        return x

    def rearrange_to_original(self, x, x_shape):
        h, w = x_shape
        x = rearrange(x, 'b c h w p1 p2 -> b c (h p1) (w p2)', p1=self.patch_size, p2=self.patch_size)
        x = x[:, :, :h, :w]  # Slice out the original height and width
        return x

    def forward(self, x, mask):
        b, c, h, w = x.shape
        # print(mask.shape)
        # print(x.shape)

        # spatial mask: (B, 1, H, W)
        mask = get_active_mask(h, w, mask)

        # Q, K, V
        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(x))
        k, v = kv.chunk(2, dim=1)

        # apply mask before frequency interaction
        q = q * mask.expand_as(q)
        k = k * mask.expand_as(k)
        v = v * mask.expand_as(v)

        q = self.pad_and_rearrange(q)
        k = self.pad_and_rearrange(k)

        q_fft = torch.fft.rfft2(q.float())
        k_fft = torch.fft.rfft2(k.float())
        out = q_fft * k_fft
        out = torch.fft.irfft2(out, s=(self.patch_size, self.patch_size))

        out = self.rearrange_to_original(out, (h, w))

        out = self.norm(out)
        out = out * v

        out = self.proj_out(out)
        return out


##########################################################################
## Adapter Block
class ModExpert(nn.Module):
    def __init__(self, dim: int, rank: int, func: nn.Module, depth: int, patch_size: int, kernel_size: int):
        super(ModExpert, self).__init__()

        self.depth = depth
        self.proj = nn.ModuleList([
            nn.Conv2d(dim, rank, kernel_size=1, padding=0, bias=False),
            nn.Conv2d(dim, rank, kernel_size=1, padding=0, bias=False),
            nn.Conv2d(rank, dim, kernel_size=1, padding=0, bias=False)
        ])

        self.body = func(rank, kernel_size=kernel_size, patch_size=patch_size)

    def process(self, x, shared, mask):
        # 因为卷积核为1x1不会感知到mask区域,不用乘以mask,body为FFTAttention里面有mask
        shortcut = x
        x = self.proj[0](x)
        x = self.body(x, mask) * F.silu(self.proj[1](shared))
        x = self.proj[2](x)
        return x + shortcut

    def feat_extract(self, feats, shared, mask):
        for _ in range(self.depth):
            feat = self.process(feats, shared, mask)
        return feat

    def forward(self, x, shared, mask):
        b, c, h, w = x.shape

        if b == 0:
            return x
        else:
            x = self.feat_extract(x, shared, mask)
            return x


###########################################################################
class MySequential(nn.Sequential):
    def forward(self, x1, x2, mask):
        # Iterate through all layers in sequential order
        for layer in self:
            # Check if the layer takes two inputs (i.e., custom layers)
            if isinstance(layer, nn.Module):
                # Pass both inputs to the layer
                x1 = layer(x1, x2, mask)
            else:
                # For non-module layers, pass the two inputs directly
                x1 = layer(x1, x2, mask)
        return x1


## Adapter Layer
class AdapterLayer(nn.Module):
    def __init__(self,
                 dim: int, rank: int, num_experts: int = 4, top_k: int = 2, expert_layer: nn.Module = FFTAttention, stage_depth: int = 1,
                 depth_type: str = "lin", rank_type: str = "constant", freq_dim: int = 128,
                 with_complexity: bool = False, complexity_scale: str = "min"):
        super().__init__()

        self.tau = 1
        self.loss = None
        self.top_k = top_k
        self.noise_eps = 1e-2
        self.num_experts = num_experts

        patch_sizes = [2 ** (i + 2) for i in range(num_experts)]
        kernel_sizes = [3 + (2 * i) for i in range(num_experts)]

        if depth_type == "lin":
            depths = [stage_depth + i for i in range(num_experts)]
        elif depth_type == "double":
            depths = [stage_depth + (2 * i) for i in range(num_experts)]
        elif depth_type == "exp":
            depths = [2 ** (i) for i in range(num_experts)]
        elif depth_type == "fact":
            depths = [math.factorial(i + 1) for i in range(num_experts)]
        elif isinstance(depth_type, int):
            depths = [depth_type for _ in range(num_experts)]
        elif depth_type == "constant":
            depths = [stage_depth for i in range(num_experts)]
        else:
            raise (NotImplementedError)

        if rank_type == "constant":
            ranks = [rank for _ in range(num_experts)]
        elif rank_type == "lin":
            ranks = [rank + i for i in range(num_experts)]
        elif rank_type == "double":
            ranks = [rank + (2 * i) for i in range(num_experts)]
        elif rank_type == "exp":
            ranks = [rank ** (i + 1) for i in range(num_experts)]
        elif rank_type == "fact":
            ranks = [math.factorial(rank + i) for i in range(num_experts)]
        elif rank_type == "spread":
            ranks = [dim // (2 ** i) for i in range(num_experts)][::-1]
        else:
            raise (NotImplementedError)

        self.experts = nn.ModuleList([
            MySequential(*[ModExpert(dim, rank=rank, func=expert_layer, depth=depth, patch_size=patch, kernel_size=kernel)])
            for idx, (depth, rank, patch, kernel) in enumerate(zip(depths, ranks, patch_sizes, kernel_sizes))
        ])

        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1, padding=0, bias=False)
        # TODO:测试的时候也会计算专家复杂度从而计算损失,这个是不需要的,如果是测量运行速度
        expert_complexity = torch.tensor([sum(p.numel() for p in expert.parameters()) for expert in self.experts])
        self.routing = RoutingFunction(
            dim, freq_dim,
            num_experts=num_experts, k=top_k,
            complexity=expert_complexity, use_complexity_bias=with_complexity, complexity_scale=complexity_scale
        )

    def forward(self, x, freq_emb, shared, mask):
        # 路由:加入load和complex损失,平衡专家训练
        # 路由前需要mask,在池化
        gates, top_k_indices, top_k_values, aux_loss = self.routing(x, freq_emb, mask)
        self.loss = aux_loss

        # routing
        if self.training:
            # 训练的时候所有专家都参与前向传播,用于损失反向优化
            dispatcher = SparseDispatcher(self.num_experts, gates)
            # Batch维度分发给不同专家
            expert_inputs = dispatcher.dispatch(x)
            expert_shared_intputs = dispatcher.dispatch(shared)
            expert_mask_intputs = dispatcher.dispatch(mask)  # mask 也要分发
            expert_outputs = [self.experts[exp](expert_inputs[exp], expert_shared_intputs[exp], expert_mask_intputs[exp].unsqueeze(1)) for exp in
                              range(len(self.experts))]
            out = dispatcher.combine(expert_outputs, multiply_by_gates=True)
        else:
            # 测试的时候选取top-k个专家前向传播
            # 测试的时候选取前Tok-K个专家处理这Batch个维度,不用分发而是加权和
            selected_experts = [self.experts[i] for i in top_k_indices.squeeze(0)]  # Select the corresponding experts
            expert_outputs = torch.stack([expert(x, shared, mask) for expert in selected_experts], dim=1)
            gates = gates.gather(1, top_k_indices)
            weighted_outputs = gates.unsqueeze(2).unsqueeze(3).unsqueeze(4) * expert_outputs
            out = weighted_outputs.sum(dim=1)  # Sum across the top-k dimension to get the final output

        out = self.proj_out(out)
        return out


class RoutingFunction(nn.Module):
    def __init__(self, dim, freq_dim, num_experts, k, complexity, use_complexity_bias: bool = True, complexity_scale: str = "max"):
        super(RoutingFunction, self).__init__()

        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            Rearrange('b c 1 1 -> b c'),
            nn.Linear(dim, num_experts, bias=False)
        )
        self.freq_gate = nn.Linear(freq_dim, num_experts, bias=False)
        if complexity_scale == "min":
            complexity = complexity / complexity.min()
        elif complexity_scale == "max":
            complexity = complexity / complexity.max()
        self.register_buffer('complexity', complexity)

        self.k = k
        self.tau = 1
        self.num_experts = num_experts
        self.noise_std = (1.0 / num_experts) * 1.0
        self.use_complexity_bias = use_complexity_bias

    def forward(self, x, freq_emb, mask):
        b, c, h, w = x.shape
        # spatial mask: (B, 1, H, W),不用mask输入已经经过mask后了只需要计算即可
        mask = get_active_mask(h, w, mask)
        x = self.gate[0](x)  # AdaptiveAvgPool2d(1)
        x = x * (h * w / mask.sum(dim=(-2, -1), keepdim=True))
        x = self.gate[1](x)  # Rearrange('b c 1 1 -> b c')
        logits = self.gate[2](x) + self.freq_gate(freq_emb)  # Linear+freq
        # logits = self.gate(x) + self.freq_gate(freq_emb)
        if self.training:
            loss_imp = self.importance_loss(logits.softmax(dim=-1))
        else:
            # TODO 测试的时候也输出loss打印
            loss_imp = self.importance_loss(logits.softmax(dim=-1))
            pass
        noise = torch.randn_like(logits) * self.noise_std
        noisy_logits = logits + noise
        gating_scores = noisy_logits.softmax(dim=-1)
        top_k_values, top_k_indices = torch.topk(gating_scores, self.k, dim=-1)

        # Final auxiliary loss
        if self.training:
            loss_load = self.load_loss(logits, noisy_logits, self.noise_std)
            aux_loss = 0.5 * loss_imp + 0.5 * loss_load
        else:
            # TODO 测试的时候也输出loss打印
            loss_load = self.load_loss(logits, noisy_logits, self.noise_std)
            aux_loss = 0.5 * loss_imp + 0.5 * loss_load
            # aux_loss = 0

        gates = torch.zeros_like(logits).scatter_(1, top_k_indices, top_k_values)
        return gates, top_k_indices, top_k_values, aux_loss

    def importance_loss(self, gating_scores):
        importance = gating_scores.sum(dim=0)
        importance = importance * (self.complexity * self.tau) if self.use_complexity_bias else importance
        imp_mean = importance.mean()
        imp_std = importance.std()
        loss_imp = (imp_std / (imp_mean + 1e-8)) ** 2
        return loss_imp

    def load_loss(self, logits, logits_noisy, noise_std):
        # Compute the noise threshold
        thresholds = torch.topk(logits_noisy, self.k, dim=-1).indices[:, -1]

        # Compute the load for each expert
        threshold_per_item = torch.sum(
            F.one_hot(thresholds, self.num_experts) * logits_noisy,
            dim=-1
        )

        # Calculate noise required to win
        noise_required_to_win = threshold_per_item.unsqueeze(-1) - logits
        noise_required_to_win /= noise_std

        # Probability of being above the threshold
        normal_dist = Normal(0, 1)
        p = 1. - normal_dist.cdf(noise_required_to_win)

        # Compute mean probability for each expert over examples
        p_mean = p.mean(dim=0)

        # Compute p_mean's coefficient of variation squared
        p_mean_std = p_mean.std()
        p_mean_mean = p_mean.mean()
        loss_load = (p_mean_std / (p_mean_mean + 1e-8)) ** 2

        return loss_load


class TransformerMoEBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, expert_layer, complexity_scale=None,
                 rank=None, num_experts=None, top_k=None, depth_type=None, rank_type=None, stage_depth=None, freq_dim: int = 128,
                 with_complexity: bool = False):
        super().__init__()

        self.norms = nn.ModuleList([
            LayerNorm(dim, LayerNorm_type),
            LayerNorm(dim, LayerNorm_type),
        ])

        self.proj = nn.ModuleList([
            nn.Conv2d(dim, dim, kernel_size=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        ])

        self.shared = Attention(dim, num_heads, bias)
        self.mixer = CrossAttention(dim, num_heads=num_heads, bias=bias)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

        self.adapter = AdapterLayer(
            dim, rank,
            top_k=top_k, num_experts=num_experts, expert_layer=expert_layer, freq_dim=freq_dim,
            depth_type=depth_type, rank_type=rank_type, stage_depth=stage_depth,
            with_complexity=with_complexity, complexity_scale=complexity_scale
        )

    def forward(self, x, freq_emb, mask):
        shortcut = x
        x = self.norms[0](x)

        x_s = self.proj[0](x)
        x_a = self.proj[1](x)
        x_s = self.shared(x_s, mask)
        x_a = self.adapter(x_a, freq_emb, x_s, mask)
        x = self.mixer(x_a, x_s, mask) + shortcut

        x = x + self.ffn(self.norms[1](x), mask)
        return x, self.adapter.loss


class TransformerMoEGroup(nn.Module):
    def __init__(self,
                 dim: int, num_heads: int, num_blocks: int, ffn_expansion: int, LayerNorm_type: str, bias: bool, complexity_scale=None,
                 rank=None, num_experts=None, expert_layer=None, top_k=None, depth_type=None, stage_depth=None, rank_type=None, freq_dim: int = 128,
                 with_complexity: bool = False):
        super().__init__()

        self.loss = None
        self.num_blocks = num_blocks

        self.layers = nn.ModuleList([])
        for i in range(num_blocks):
            self.layers.append(
                TransformerMoEBlock(
                    dim, num_heads, ffn_expansion, bias, LayerNorm_type,
                    expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                    stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                    depth_type=depth_type, rank_type=rank_type, with_complexity=with_complexity
                )
            )

    def forward(self, x, freq_emb, mask):
        self.loss = 0
        for i in range(len(self.layers)):
            x, loss = self.layers[i](x, freq_emb, mask)
            self.loss += loss
        return x


class DualTransformerMoEGroup(nn.Module):
    def __init__(self,
                 dim: int, num_heads: int, num_blocks: int, ffn_expansion: int, LayerNorm_type: str, bias: bool, complexity_scale=None,
                 rank=None, num_experts=None, expert_layer=None, top_k=None, depth_type=None, stage_depth=None, rank_type=None, freq_dim: int = 128,
                 with_complexity: bool = False):
        super().__init__()

        self.loss = None
        self.num_blocks = num_blocks

        # TODO: 替换为ControlFusion的FFT freq
        # 跨模态频率引导Routing
        self.freq_embed_A = FrequencyEmbedding(freq_dim)
        self.freq_embed_B = FrequencyEmbedding(freq_dim)

        # self.freq_embed_A = FFTFrequencyEmbedding(freq_dim)
        # self.freq_embed_B = FFTFrequencyEmbedding(freq_dim)

        # self.freq_guide_B2A=nn.Linear(freq_dim, freq_dim)
        # self.freq_guide_A2B=nn.Linear(freq_dim, freq_dim)

        self.layers_A = nn.ModuleList([])
        for i in range(num_blocks):
            self.layers_A.append(
                TransformerMoEBlock(
                    dim, num_heads, ffn_expansion, bias, LayerNorm_type,
                    expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                    stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                    depth_type=depth_type, rank_type=rank_type, with_complexity=with_complexity
                )
            )

        self.layers_B = nn.ModuleList([])
        for i in range(num_blocks):
            self.layers_B.append(
                TransformerMoEBlock(
                    dim, num_heads, ffn_expansion, bias, LayerNorm_type,
                    expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                    stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                    depth_type=depth_type, rank_type=rank_type, with_complexity=with_complexity
                )
            )

    def forward(self, x_a, x_b, mask_a, mask_b):
        self.loss = 0

        # TODO: 频率策略,1.直接跨模态相加;2.cat后mlp;3.使用余弦相似度判断频率相似是否需要互补
        freq_embed_x_a = self.freq_embed_A(x_a, mask_a)  # Batch C
        freq_embed_x_b = self.freq_embed_B(x_b, mask_b)

        # Version1
        freq_emb = freq_embed_x_a + freq_embed_x_b

        # Version2
        # cos_sim = F.cosine_similarity(freq_embed_x_a, freq_embed_x_b, dim=-1)  # Shape [Batch]
        # gamma = (1 - cos_sim).unsqueeze(-1)  # [Batch,1]
        # # 跨模态引导项
        # delta_a = self.freq_guide_B2A(freq_embed_x_b)  # B -> A
        # delta_b = self.freq_guide_A2B(freq_embed_x_a)  # A -> B
        # # 引导修正
        # freq_embed_x_a = freq_embed_x_a + gamma * delta_a
        # freq_embed_x_b = freq_embed_x_b + gamma * delta_b

        for i in range(len(self.layers_A)):
            x_a, loss = self.layers_A[i](x_a, freq_emb, mask_a)
            self.loss += loss

        for i in range(len(self.layers_B)):
            x_b, loss = self.layers_B[i](x_b, freq_emb, mask_b)
            self.loss += loss
        return x_a, x_b


# 参数共享,用于互补掩码预训练
class SharedTransformerMoEGroup(nn.Module):
    def __init__(self,
                 dim: int, num_heads: int, num_blocks: int, ffn_expansion: int, LayerNorm_type: str, bias: bool, complexity_scale=None,
                 rank=None, num_experts=None, expert_layer=None, top_k=None, depth_type=None, stage_depth=None, rank_type=None, freq_dim: int = 128,
                 with_complexity: bool = False):
        super().__init__()

        self.loss = None
        self.num_blocks = num_blocks

        # 跨模态频率引导Routing
        self.freq_embed = FrequencyEmbedding(freq_dim)

        self.freq_guide = nn.Linear(freq_dim, freq_dim)

        self.layers = nn.ModuleList([])
        for i in range(num_blocks):
            self.layers.append(
                TransformerMoEBlock(
                    dim, num_heads, ffn_expansion, bias, LayerNorm_type,
                    expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                    stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                    depth_type=depth_type, rank_type=rank_type, with_complexity=with_complexity
                )
            )

    def forward(self, x_a, x_b, mask_a, mask_b):
        self.loss = 0

        freq_embed_x_a = self.freq_embed(x_a, mask_a)  # Batch C
        freq_embed_x_b = self.freq_embed(x_b, mask_b)

        # TODO: 根据实验看哪个Version好再决定
        # Version1
        # freq_emb = freq_embed_x_a + freq_embed_x_b

        # Version2
        cos_sim = F.cosine_similarity(freq_embed_x_a, freq_embed_x_b, dim=-1)  # Shape [Batch]
        gamma = (1 - cos_sim).unsqueeze(-1)  # [Batch,1]
        # # 跨模态引导项
        delta_a = self.freq_guide(freq_embed_x_b)  # B -> A
        delta_b = self.freq_guide(freq_embed_x_a)  # A -> B
        # # 引导修正
        freq_embed_x_a = freq_embed_x_a + gamma * delta_a
        freq_embed_x_b = freq_embed_x_b + gamma * delta_b

        for i in range(len(self.layers)):
            x_a, loss = self.layers[i](x_a, freq_embed_x_a, mask_a)
            self.loss += loss

        for i in range(len(self.layers)):
            x_b, loss = self.layers[i](x_b, freq_embed_x_b, mask_b)
            self.loss += loss
        return x_a, x_b
