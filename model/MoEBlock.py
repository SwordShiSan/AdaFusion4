import torch
import torch.nn as nn
import torch.nn.functional as F

import math
from einops import rearrange
from einops.layers.torch import Rearrange
from torch.distributions.normal import Normal
from typing import Optional, List, Tuple

from .ModuleUtils import LayerNorm, Attention, FeedForward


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

    def forward(self, x):
        x = self.high_conv(x)
        x = x.mean(dim=(-2, -1))
        x = self.mlp(x)
        return x


class RUM(nn.Module):
    """Predict soft, directional strengths for auxiliary frequency evidence."""

    def __init__(self, freq_dim, hidden_dim=64, num_control_experts=4):
        super().__init__()
        self.register_buffer("actions", torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
        self.action_softmax = nn.Softmax(dim=-1)
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Linear(freq_dim * 4, hidden_dim), nn.GELU()) for _ in range(2)
        ])
        self.gates = nn.ModuleList([nn.Sequential(nn.Linear(hidden_dim, num_control_experts), nn.Softmax(dim=-1))
                                    for _ in range(2)])
        self.experts = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 4))
                for _ in range(num_control_experts)
            ]) for _ in range(2)
        ])
        self._initialize_action_scores()

    def _initialize_action_scores(self):
        # Start close to the original full-frequency-sum path while keeping soft gradients.
        for direction_experts in self.experts:
            for expert in direction_experts:
                nn.init.zeros_(expert[-1].bias)
                with torch.no_grad():
                    expert[-1].bias[-1] = 4.0

    def _predict_strength(self, target_freq, auxiliary_freq, direction):
        descriptor = torch.cat([
            target_freq, auxiliary_freq, target_freq - auxiliary_freq, target_freq * auxiliary_freq
        ], dim=-1)
        hidden = self.projections[direction](descriptor)
        gate_weights = self.gates[direction](hidden)
        action_scores = torch.stack([expert(hidden) for expert in self.experts[direction]], dim=1)
        action_scores = (action_scores * gate_weights.unsqueeze(-1)).sum(dim=1)
        # The no-op action has a fixed zero score; the expected action stays differentiable.
        action_scores = torch.cat([action_scores.new_zeros(action_scores.size(0), 1), action_scores], dim=-1)
        action_weights = self.action_softmax(action_scores)
        return (action_weights * self.actions.to(action_weights)).sum(dim=-1, keepdim=True)

    def forward(self, freq_a, freq_b):
        alpha_a = self._predict_strength(freq_a, freq_b, direction=0)
        alpha_b = self._predict_strength(freq_b, freq_a, direction=1)
        return alpha_a, alpha_b


class TUM(nn.Module):
    """Predict soft, directional strengths for spatial and frequency-aware residuals."""

    def __init__(self, dim, freq_dim=0, hidden_dim=64, num_control_experts=4):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.experiment_version = "version3_loss"
        self.freq_dim = freq_dim
        self.pool = nn.AdaptiveAvgPool2d(1)
        # 旧版残差频谱：
        # self.frequency_pool = nn.AdaptiveAvgPool2d((8, 8))
        # self.frequency_band_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.num_control_experts = num_control_experts
        # Version 1 (FreqSoft) and Version 2 (Grad8) are prior experiments.
        # Version 3 adds confident routing loss; Version 4 adds spatial actions.
        self.route_entropy_weight = 1.0
        self.loss = None
        self.spatial_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.spatial_action_head = None
        self.moe_prior_projections = None
        self.spatial_route_projections = None
        self.spatial_route_gates = None
        self.spatial_route_experts = None
        self.register_buffer("actions", torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
        self.action_softmax = nn.Softmax(dim=-1)
        # 旧版使用 4×4 频谱，新版沿水平、垂直方向各提取 4 个结构统计量。
        # descriptor_dim = dim * 3 + 1 + freq_dim * 2 + 4 * 4
        descriptor_dim = dim * 3 + 1 + freq_dim * 2 + 2 * 4
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Linear(descriptor_dim, hidden_dim), nn.GELU()) for _ in range(2)
        ])
        self.gates = nn.ModuleList([nn.Linear(hidden_dim, num_control_experts) for _ in range(2)])
        self.gate_softmax = nn.Softmax(dim=-1)
        self.experts = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 4))
                for _ in range(num_control_experts)
            ]) for _ in range(2)
        ])
        self._initialize_action_scores()

    def set_experiment_version(self, version):
        self.experiment_version = version
        self.route_entropy_weight = 1.0 if version == "version3_loss" else 0.0

        # Versions 4 and 5 retain the global action map; Version 5 adds a
        # zero-initialized projection for the decoder MoE route prior.
        if version in {"version4_module", "version5_route_prior"} and self.spatial_action_head is None:
            self.spatial_action_head = nn.Conv2d(self.dim * 2, 5, kernel_size=1)
            nn.init.zeros_(self.spatial_action_head.weight)
            nn.init.zeros_(self.spatial_action_head.bias)

        if version == "version5_route_prior" and self.moe_prior_projections is None:
            self.moe_prior_projections = nn.ModuleList([
                nn.Linear(self.num_control_experts, self.hidden_dim, bias=False) for _ in range(2)
            ])
            for projection in self.moe_prior_projections:
                nn.init.zeros_(projection.weight)

        # Version 6 routes each 4x4 location over small action-correction
        # experts. Zero-initialized experts initially preserve Version 4's map.
        if version == "version6_spatial_moe" and self.spatial_route_projections is None:
            local_dim = self.dim * 3 + 6 + self.freq_dim * 2
            self.spatial_route_projections = nn.ModuleList([
                nn.Sequential(nn.Conv2d(local_dim, self.hidden_dim, kernel_size=1), nn.GELU())
                for _ in range(2)
            ])
            self.spatial_route_gates = nn.ModuleList([
                nn.Conv2d(self.hidden_dim, self.num_control_experts, kernel_size=1) for _ in range(2)
            ])
            self.spatial_route_experts = nn.ModuleList([
                nn.ModuleList([
                    nn.Conv2d(self.hidden_dim, 4, kernel_size=1) for _ in range(self.num_control_experts)
                ]) for _ in range(2)
            ])
            for direction_experts in self.spatial_route_experts:
                for expert in direction_experts:
                    nn.init.zeros_(expert.weight)
                    nn.init.zeros_(expert.bias)

    def _initialize_action_scores(self):
        # Begin near the original full residual addition.
        for direction_experts in self.experts:
            for expert in direction_experts:
                nn.init.zeros_(expert[-1].bias)
                with torch.no_grad():
                    expert[-1].bias[-1] = 4.0

    # def _frequency_summary(self, residual):
    #     pooled = self.frequency_pool(residual).mean(dim=1, keepdim=True).float()
    #     spectrum = torch.fft.fftshift(torch.fft.fft2(pooled, dim=(-2, -1)), dim=(-2, -1)).abs()
    #     spectrum = torch.log1p(spectrum)
    #     return self.frequency_band_pool(spectrum).flatten(1).to(residual.dtype)

    def _structure_summary(self, target, residual):
        stats = []
        eps = 1e-6
        for axis in (-1, -2):  # 水平、垂直分别归约，避免堆叠两张方向特征图。
            if target.size(axis) == 1:
                stats.extend([target.new_zeros(target.size(0))] * 4)
                continue
            target_edges = target.diff(dim=axis).float().abs().flatten(1)
            residual_edges = residual.diff(dim=axis).float().abs().flatten(1)
            target_mean = target_edges.mean(dim=1)
            residual_mean = residual_edges.mean(dim=1)
            log_ratio = (residual_mean + eps).log() - (target_mean + eps).log()
            norm_product = target_edges.norm(dim=1) * residual_edges.norm(dim=1)
            alignment = (target_edges * residual_edges).sum(dim=1) / (norm_product + eps)
            stats.extend([target_mean, residual_mean, log_ratio, alignment])
        return torch.stack(stats, dim=1).to(residual.dtype)

    def _soft_expert_scores(self, hidden, direction):
        # 原始直接堆叠加权写法保留作对照：
        # gate_weights = self.gates[direction](hidden).softmax(dim=-1)
        # action_scores = torch.stack([expert(hidden) for expert in self.experts[direction]], dim=1)
        # action_scores = (action_scores * gate_weights.unsqueeze(-1)).sum(dim=1)
        gate_weights = self.gate_softmax(self.gates[direction](hidden).float())
        dispatcher = SparseDispatcher(self.num_control_experts, gate_weights)
        expert_inputs = dispatcher.dispatch(hidden.unsqueeze(-1).unsqueeze(-1))
        # Softmax gates keep the four controller experts in the mixture; no Top-k routing is used.
        expert_scores = [
            expert(expert_inputs[index].flatten(1)).unsqueeze(-1).unsqueeze(-1)
            for index, expert in enumerate(self.experts[direction])
        ]
        action_scores = dispatcher.combine(expert_scores).flatten(1).to(hidden.dtype)

        # Match the base MoE importance balance term; Top-k-specific load loss is not applicable here.
        importance = gate_weights.float().sum(dim=0)
        balance_loss = (importance.std() / (importance.mean() + 1e-8)) ** 2
        # Previous load-only objective kept for comparison:
        # return action_scores, balance_loss
        # Lower per-image entropy encourages specialization; batch balance keeps
        # expert usage spread across the training batch.
        route_entropy = -(gate_weights * gate_weights.clamp_min(1e-8).log()).sum(dim=-1).mean()
        route_entropy = route_entropy / math.log(max(self.num_control_experts, 2))
        routing_loss = balance_loss + self.route_entropy_weight * route_entropy
        return action_scores, routing_loss

    def _local_frequency_summary(self, feature):
        horizontal = feature.diff(dim=-1).abs().mean(dim=1, keepdim=True)
        vertical = feature.diff(dim=-2).abs().mean(dim=1, keepdim=True)
        horizontal = F.pad(horizontal, (0, 1, 0, 0))
        vertical = F.pad(vertical, (0, 0, 0, 1))
        return self.spatial_pool(torch.cat([horizontal, vertical], dim=1))

    def _spatial_expert_delta(self, target, auxiliary, residual, target_freq, auxiliary_freq, direction):
        local_parts = [
            self.spatial_pool(target),
            self.spatial_pool(auxiliary),
            self.spatial_pool(residual),
            self._local_frequency_summary(target),
            self._local_frequency_summary(auxiliary),
            self._local_frequency_summary(residual),
        ]
        if self.freq_dim:
            for frequency in (target_freq, auxiliary_freq):
                if frequency is None:
                    frequency = target.new_zeros(target.size(0), self.freq_dim)
                local_parts.append(frequency[:, :, None, None].expand(-1, -1, 4, 4))

        local_hidden = self.spatial_route_projections[direction](torch.cat(local_parts, dim=1))
        local_gates = torch.softmax(self.spatial_route_gates[direction](local_hidden).float(), dim=1)
        expert_deltas = torch.stack(
            [expert(local_hidden) for expert in self.spatial_route_experts[direction]], dim=1
        )
        return (expert_deltas * local_gates.unsqueeze(2).to(expert_deltas.dtype)).sum(dim=1)

    def forward(self, target, auxiliary, residual, target_freq=None, auxiliary_freq=None,
                direction=0, route_prior=None):
        target_summary = self.pool(target).flatten(1)
        auxiliary_summary = self.pool(auxiliary).flatten(1)
        residual_summary = self.pool(residual).flatten(1)
        target_scale = math.sqrt(target.shape[1] * target.shape[2] * target.shape[3])
        residual_scale = math.sqrt(residual.shape[1] * residual.shape[2] * residual.shape[3])
        target_energy = torch.linalg.vector_norm(target, dim=(1, 2, 3)).unsqueeze(-1) / target_scale
        residual_energy = torch.linalg.vector_norm(residual, dim=(1, 2, 3)).unsqueeze(-1) / residual_scale
        # 原先最后一项为 self._frequency_summary(residual)。
        descriptor_parts = [target_summary, auxiliary_summary, residual_summary,
                            residual_energy / (target_energy + 1e-6), self._structure_summary(target, residual)]
        if self.freq_dim:
            if target_freq is None:
                target_freq = target_summary.new_zeros(target_summary.size(0), self.freq_dim)
            if auxiliary_freq is None:
                auxiliary_freq = target_summary.new_zeros(target_summary.size(0), self.freq_dim)
            descriptor_parts.extend([target_freq, auxiliary_freq])

        hidden = self.projections[direction](torch.cat(descriptor_parts, dim=-1))
        if self.experiment_version == "version5_route_prior" and route_prior is not None:
            hidden = hidden + self.moe_prior_projections[direction](route_prior.to(hidden.dtype))
        action_scores, routing_loss = self._soft_expert_scores(hidden, direction)
        if direction == 0 or self.loss is None:
            self.loss = routing_loss.new_zeros(())
        self.loss = self.loss + routing_loss
        # The no-op action has a fixed zero score; the expected action stays differentiable.
        action_scores = torch.cat([action_scores.new_zeros(action_scores.size(0), 1), action_scores], dim=-1)
        if self.experiment_version in {"version4_module", "version5_route_prior"}:
            local_features = self.spatial_pool(torch.cat([target, residual], dim=1))
            local_scores = self.spatial_action_head(local_features)
            action_weights = torch.softmax(
                (action_scores[:, :, None, None] + local_scores).float(), dim=1
            ).to(residual.dtype)
            beta_low = (action_weights * self.actions.to(action_weights).view(1, 5, 1, 1)).sum(dim=1, keepdim=True)
            beta = F.interpolate(beta_low, size=residual.shape[-2:], mode="bilinear", align_corners=False)
        elif self.experiment_version == "version6_spatial_moe":
            local_delta = self._spatial_expert_delta(
                target, auxiliary, residual, target_freq, auxiliary_freq, direction
            )
            local_delta = torch.cat([local_delta.new_zeros(local_delta.size(0), 1, 4, 4), local_delta], dim=1)
            action_weights = torch.softmax(
                (action_scores[:, :, None, None] + local_delta).float(), dim=1
            ).to(residual.dtype)
            beta_low = (action_weights * self.actions.to(action_weights).view(1, 5, 1, 1)).sum(dim=1, keepdim=True)
            beta = F.interpolate(beta_low, size=residual.shape[-2:], mode="bilinear", align_corners=False)
        else:
            action_weights = self.action_softmax(action_scores)
            beta = (action_weights * self.actions.to(action_weights)).sum(dim=-1, keepdim=True)
        return beta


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

    def forward(self, x):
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

    def forward(self, x, y):
        b, c, h, w = x.shape

        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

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

    def forward(self, x):
        b, c, h, w = x.shape

        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(x))
        k, v = kv.chunk(2, dim=1)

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


class NormalExpert(nn.Module):
    def __init__(self, dim: int, **kwargs):
        super(NormalExpert, self).__init__()

        self.expert = nn.Sequential(
            nn.Conv2d(dim, dim * 2, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
        )

    def forward(self, x):
        x = self.expert(x)
        return x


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

    def process(self, x, shared):
        shortcut = x
        x = self.proj[0](x)
        x = self.body(x) * F.silu(self.proj[1](shared))
        x = self.proj[2](x)
        return x + shortcut

    def feat_extract(self, feats, shared):
        for _ in range(self.depth):
            feat = self.process(feats, shared)
        return feat

    def forward(self, x, shared):
        b, c, h, w = x.shape

        if b == 0:
            return x
        else:
            x = self.feat_extract(x, shared)
            return x


###########################################################################
class MySequential(nn.Sequential):
    def forward(self, x1, x2):
        # Iterate through all layers in sequential order
        for layer in self:
            # Check if the layer takes two inputs (i.e., custom layers)
            if isinstance(layer, nn.Module):
                # Pass both inputs to the layer
                x1 = layer(x1, x2)
            else:
                # For non-module layers, pass the two inputs directly
                x1 = layer(x1, x2)
        return x1


# From stitch Fusion
class Direct_adapter(nn.Module):
    def __init__(self, dim, xavier_init=False):
        super().__init__()

        self.adapter_down = nn.Linear(dim, 8)
        self.adapter_mid = nn.Linear(8, 8)
        self.adapter_up = nn.Linear(8, dim)

        # nn.init.xavier_uniform_(self.adapter_down.weight)
        nn.init.zeros_(self.adapter_mid.bias)
        nn.init.zeros_(self.adapter_mid.weight)
        nn.init.zeros_(self.adapter_down.weight)
        nn.init.zeros_(self.adapter_down.bias)
        nn.init.zeros_(self.adapter_up.weight)
        nn.init.zeros_(self.adapter_up.bias)
        self.dropout = nn.Dropout(0.1)
        self.dim = dim

    def forward(self, x):
        B, N, C = x.shape
        x_down = self.adapter_down(x)
        # x_down = self.act(x_down)
        x_down = F.gelu(self.adapter_mid(x_down))
        # x_down = self.act(x_down)
        x_down = self.dropout(x_down)
        x_up = self.adapter_up(x_down)
        # print("return adap x", x_up.size())
        return x_up  # .permute(0, 2, 1).reshape(B, C, H, W)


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
        expert_complexity = torch.tensor([sum(p.numel() for p in expert.parameters()) for expert in self.experts])
        self.routing = RoutingFunction(
            dim, freq_dim,
            num_experts=num_experts, k=top_k,
            complexity=expert_complexity, use_complexity_bias=with_complexity, complexity_scale=complexity_scale,
        )

    def forward(self, x, freq_emb, shared):
        # 路由:加入load和complex损失,平衡专家训练
        gates, top_k_indices, top_k_values, aux_loss = self.routing(x, freq_emb)
        self.loss = aux_loss

        # routing
        if self.training:
            # 训练的时候不同Batch的tok-k专家参与前向传播,用于损失反向优化
            dispatcher = SparseDispatcher(self.num_experts, gates)
            expert_inputs = dispatcher.dispatch(x)
            expert_shared_intputs = dispatcher.dispatch(shared)
            expert_outputs = [self.experts[exp](expert_inputs[exp], expert_shared_intputs[exp]) for exp in range(len(self.experts))]
            out = dispatcher.combine(expert_outputs, multiply_by_gates=True)
        else:
            # 测试的时候选取top-k个专家前向传播
            selected_experts = [self.experts[i] for i in top_k_indices.squeeze(0)]  # Select the corresponding experts
            expert_outputs = torch.stack([expert(x, shared) for expert in selected_experts], dim=1)
            gates = gates.gather(1, top_k_indices)
            weighted_outputs = gates.unsqueeze(2).unsqueeze(3).unsqueeze(4) * expert_outputs
            out = weighted_outputs.sum(dim=1)  # Sum across the top-k dimension to get the final output

        out = self.proj_out(out)
        return out


class RoutingFunction(nn.Module):
    def __init__(self, dim, freq_dim, num_experts, k, complexity, use_complexity_bias: bool = True,
                 complexity_scale: str = "max"):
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

    def forward(self, x, freq_emb):
        logits = self.gate(x) + self.freq_gate(freq_emb)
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


class MoECrossModulationModule(nn.Module):
    def __init__(self, dim, num_heads, bias, LayerNorm_type, expert_layer, complexity_scale=None,
                 rank=None, num_experts=None, top_k=None, depth_type=None, rank_type=None, stage_depth=None, freq_dim: int = 128,
                 with_complexity: bool = False):
        super().__init__()

        self.loss = None
        self.norms_self = nn.ModuleList([
            LayerNorm(dim, LayerNorm_type),
            LayerNorm(dim, LayerNorm_type),
        ])

        self.norms_cross_x_y = nn.ModuleList([
            LayerNorm(dim, LayerNorm_type),
            LayerNorm(dim, LayerNorm_type),
        ])

        self.norms_cross_y_x = nn.ModuleList([
            LayerNorm(dim, LayerNorm_type),
            LayerNorm(dim, LayerNorm_type),
        ])

        self.attention_x = MoEAttention(dim, num_heads, bias,
                                        expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                                        stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                                        depth_type=depth_type, rank_type=rank_type, with_complexity=with_complexity)
        self.attention_y = MoEAttention(dim, num_heads, bias,
                                        expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                                        stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                                        depth_type=depth_type, rank_type=rank_type, with_complexity=with_complexity)
        # x_y:x提供query,y提供kv,return x+att_out
        self.cross_attention_x_y = MoECrossAttention(dim, num_heads, bias,
                                                     expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                                                     stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                                                     depth_type=depth_type, rank_type=rank_type, with_complexity=with_complexity)
        self.cross_attention_y_x = MoECrossAttention(dim, num_heads, bias,
                                                     expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                                                     stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                                                     depth_type=depth_type, rank_type=rank_type, with_complexity=with_complexity)

    def forward(self, x, y, x_freq_emb=None, y_freq_emb=None):
        self.loss = 0
        # self attention restoration modulation
        # 先进行模态内的多专家恢复
        x = x + self.attention_x(self.norms_self[0](x), x_freq_emb)
        y = y + self.attention_y(self.norms_self[1](y), y_freq_emb)
        # cross attention restoration modulation and fusion
        # 跨模态的引导恢复和融合
        # x充当q,y充当kv,x+x_y;x_y视为对方模态信息的恢复引导,相加视为融合
        x = x + self.cross_attention_x_y(self.norms_cross_x_y[0](x), self.norms_cross_x_y[1](y), x_freq_emb)
        y = y + self.cross_attention_y_x(self.norms_cross_y_x[0](y), self.norms_cross_y_x[1](x), y_freq_emb)

        self.loss += self.attention_x.loss
        self.loss += self.attention_y.loss
        self.loss += self.cross_attention_x_y.loss
        self.loss += self.cross_attention_y_x.loss

        return y


class MoECrossFusionModule(nn.Module):
    def __init__(self, dim, num_heads, bias, LayerNorm_type, expert_layer, complexity_scale=None,
                 rank=None, num_experts=None, top_k=None, depth_type=None, rank_type=None, stage_depth=None, freq_dim: int = 128,
                 with_complexity: bool = False):
        super().__init__()

        self.loss = None
        self.norms_cross = nn.ModuleList([
            LayerNorm(dim, LayerNorm_type),
            LayerNorm(dim, LayerNorm_type),
        ])

        # x_y:x提供query,y提供kv,return x+att_out
        self.cross_attention_x_y = MoECrossAttention(dim, num_heads, bias,
                                                     expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                                                     stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                                                     depth_type=depth_type, rank_type=rank_type, with_complexity=with_complexity)
        self.cross_attention_y_x = MoECrossAttention(dim, num_heads, bias,
                                                     expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                                                     stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                                                     depth_type=depth_type, rank_type=rank_type, with_complexity=with_complexity)

        self.proj_out = nn.ModuleList([
            nn.Conv2d(dim, dim, kernel_size=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        ])

        self.fusion = nn.Conv2d(dim * 2, dim, kernel_size=1, padding=0, bias=False)
        self.tum = TUM(dim, freq_dim=freq_dim)

    def forward(self, x, y, x_freq_emb=None, y_freq_emb=None):
        self.loss = 0
        shortcut_x, shortcut_y = x, y
        # cross attention restoration modulation and fusion
        # 跨模态的引导恢复和融合
        # x充当q,y充当kv,x+x_y;x_y视为对方模态信息的恢复引导,相加视为融合
        if self.tum.experiment_version == "version5_route_prior":
            residual_xy, route_prior_xy = self.cross_attention_x_y(
                self.norms_cross[0](x), self.norms_cross[1](shortcut_y),
                x_freq_emb, return_route_prior=True
            )
        else:
            residual_xy = self.cross_attention_x_y(
                self.norms_cross[0](x), self.norms_cross[1](shortcut_y), x_freq_emb
            )
            route_prior_xy = None
        beta_xy = self.tum(x, shortcut_y, residual_xy, x_freq_emb, y_freq_emb,
                           direction=0, route_prior=route_prior_xy)
        # x = x + residual_xy  # 原始残差写法
        beta_xy = beta_xy.view(-1, 1, 1, 1) if beta_xy.ndim == 2 else beta_xy
        x = x + beta_xy * residual_xy

        if self.tum.experiment_version == "version5_route_prior":
            residual_yx, route_prior_yx = self.cross_attention_y_x(
                self.norms_cross[1](y), self.norms_cross[0](shortcut_x),
                y_freq_emb, return_route_prior=True
            )
        else:
            residual_yx = self.cross_attention_y_x(
                self.norms_cross[1](y), self.norms_cross[0](shortcut_x), y_freq_emb
            )
            route_prior_yx = None
        beta_yx = self.tum(y, shortcut_x, residual_yx, y_freq_emb, x_freq_emb,
                           direction=1, route_prior=route_prior_yx)
        # y = y + residual_yx  # 原始残差写法
        beta_yx = beta_yx.view(-1, 1, 1, 1) if beta_yx.ndim == 2 else beta_yx
        y = y + beta_yx * residual_yx

        x = self.proj_out[0](x)
        y = self.proj_out[1](y)

        fusion = self.fusion(torch.cat([x, y], dim=1))

        self.loss += self.cross_attention_x_y.loss
        self.loss += self.cross_attention_y_x.loss

        return fusion


class MoEAttention(nn.Module):
    def __init__(self, dim, num_heads, bias, expert_layer, complexity_scale=None,
                 rank=None, num_experts=None, top_k=None, depth_type=None, rank_type=None, stage_depth=None, freq_dim: int = 128,
                 with_complexity: bool = False):
        super().__init__()

        self.loss = None
        self.proj = nn.ModuleList([
            nn.Conv2d(dim, dim, kernel_size=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        ])

        self.shared = Attention(dim, num_heads, bias)
        self.mixer = CrossAttention(dim, num_heads=num_heads, bias=bias)

        self.adapter = AdapterLayer(
            dim, rank,
            top_k=top_k, num_experts=num_experts, expert_layer=expert_layer, freq_dim=freq_dim,
            depth_type=depth_type, rank_type=rank_type, stage_depth=stage_depth,
            with_complexity=with_complexity, complexity_scale=complexity_scale
        )

    def forward(self, x, freq_emb=None):
        x_s = self.proj[0](x)
        x_a = self.proj[1](x)
        x_s = self.shared(x_s)
        x_a = self.adapter(x_a, freq_emb, x_s)
        x = self.mixer(x_a, x_s)
        self.loss = self.adapter.loss

        return x


class MoECrossAttention(nn.Module):
    def __init__(self, dim, num_heads, bias, expert_layer, complexity_scale=None,
                 rank=None, num_experts=None, top_k=None, depth_type=None, rank_type=None, stage_depth=None, freq_dim: int = 128,
                 with_complexity: bool = False):
        super().__init__()

        self.loss = None
        self.proj = nn.ModuleList([
            nn.Conv2d(dim, dim, kernel_size=1, padding=0),
            nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        ])

        self.shared = Attention(dim, num_heads, bias)
        self.mixer = CrossAttention(dim, num_heads=num_heads, bias=bias)

        self.adapter = AdapterLayer(
            dim, rank,
            top_k=top_k, num_experts=num_experts, expert_layer=expert_layer, freq_dim=freq_dim,
            depth_type=depth_type, rank_type=rank_type, stage_depth=stage_depth,
            with_complexity=with_complexity, complexity_scale=complexity_scale
        )

    def forward(self, x, y, x_freq_emb=None, return_route_prior=False):
        # x作为MoE query,y作为kv,freq_emb=x;
        y = self.proj[0](y)
        x = self.proj[1](x)

        y = self.shared(y)  # kv
        route_prior = None
        if return_route_prior:
            # Clean dense preference used as a TUM cue; base noisy Top-k routing is unchanged.
            with torch.no_grad():
                route_logits = self.adapter.routing.gate(x)
                if x_freq_emb is not None:
                    route_logits = route_logits + self.adapter.routing.freq_gate(x_freq_emb)
                route_prior = torch.softmax(route_logits.float(), dim=-1).to(x.dtype)
        x = self.adapter(x, x_freq_emb, y)  # q

        x_y = self.mixer(x, y)  # cross att
        self.loss = self.adapter.loss

        if return_route_prior:
            return x_y, route_prior
        return x_y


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

    def forward(self, x, freq_emb=None):
        shortcut = x
        x = self.norms[0](x)

        x_s = self.proj[0](x)
        x_a = self.proj[1](x)
        x_s = self.shared(x_s)
        x_a = self.adapter(x_a, freq_emb, x_s)
        x = self.mixer(x_a, x_s) + shortcut

        x = x + self.ffn(self.norms[1](x))
        return x, self.adapter.loss


# Encoder中,除了基础的TransformerMoEBlock之外,还有跨模态的adapter,在内部att之后适配对方模态信息
class TransformerMoECrossDualBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, expert_layer, complexity_scale=None,
                 rank=None, num_experts=None, top_k=None, depth_type=None, rank_type=None, stage_depth=None, freq_dim: int = 128,
                 with_complexity: bool = False):
        super().__init__()

        self.loss = None
        self.norms_self = nn.ModuleList([
            LayerNorm(dim, LayerNorm_type),
            LayerNorm(dim, LayerNorm_type),
        ])

        self.norms_cross = nn.ModuleList([
            LayerNorm(dim, LayerNorm_type),
            LayerNorm(dim, LayerNorm_type),
        ])

        self.norms_ffn = nn.ModuleList([
            LayerNorm(dim, LayerNorm_type),
            LayerNorm(dim, LayerNorm_type),
        ])

        self.attention_x = MoEAttention(dim, num_heads, bias,
                                        expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                                        stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                                        depth_type=depth_type, rank_type=rank_type, with_complexity=with_complexity)
        self.attention_y = MoEAttention(dim, num_heads, bias,
                                        expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                                        stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                                        depth_type=depth_type, rank_type=rank_type, with_complexity=with_complexity)
        # x_y:x提供query,y提供kv,return x+att_out;low-rank
        self.cross_attention_x_y = MoECrossAttention(dim, num_heads, bias,
                                                     expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                                                     stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                                                     depth_type=depth_type, rank_type="double", with_complexity=with_complexity)
        self.cross_attention_y_x = MoECrossAttention(dim, num_heads, bias,
                                                     expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                                                     stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                                                     depth_type=depth_type, rank_type="double", with_complexity=with_complexity)

        self.ffn_x = FeedForward(dim, ffn_expansion_factor, bias)
        self.ffn_y = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x, y, x_freq_emb=None, y_freq_emb=None):
        self.loss = 0
        shortcut_x = x
        shortcut_y = y

        # 1.self attention,先进行模态内的自注意力多专家恢复
        x = x + self.attention_x(self.norms_self[0](x), x_freq_emb)
        y = y + self.attention_y(self.norms_self[1](y), y_freq_emb)

        # 2.adapter
        # 跨模态的引导恢复(适配恢复),采用原始未经过attention的特征进行low-rank适配
        # x充当q,y充当kv,x+x_y;x_y视为对方模态信息的恢复引导,相加视为融合
        x = x + self.cross_attention_x_y(self.norms_cross[0](x), self.norms_self[1](shortcut_y), x_freq_emb)
        y = y + self.cross_attention_y_x(self.norms_cross[1](y), self.norms_self[0](shortcut_x), y_freq_emb)

        # 3.ffn
        x = x + self.ffn_x(self.norms_ffn[0](x))
        y = y + self.ffn_y(self.norms_ffn[1](y))

        self.loss += self.attention_x.loss
        self.loss += self.attention_y.loss
        self.loss += self.cross_attention_x_y.loss
        self.loss += self.cross_attention_y_x.loss

        return x, y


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

    def forward(self, x, freq_emb=None):
        self.loss = 0
        for i in range(len(self.layers)):
            x, loss = self.layers[i](x, freq_emb)
            self.loss += loss
        return x


# 双分支的Block Group,仅在路由(模态内)跨模态引导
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
        self.rum = RUM(freq_dim)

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

    def forward(self, x_a, x_b):
        self.loss = 0

        freq_embed_x_a = self.freq_embed_A(x_a)  # Batch C
        freq_embed_x_b = self.freq_embed_B(x_b)

        # 原始 Version1：两路共用频率和（保留对照）。
        # freq_emb = freq_embed_x_a + freq_embed_x_b
        # RUM 在基础 RoutingFunction 外部按方向调节传入的频率证据。
        alpha_a, alpha_b = self.rum(freq_embed_x_a, freq_embed_x_b)
        freq_emb_a = freq_embed_x_a + alpha_a * freq_embed_x_b
        freq_emb_b = freq_embed_x_b + alpha_b * freq_embed_x_a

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
            x_a, loss = self.layers_A[i](x_a, freq_emb_a)
            self.loss += loss

        for i in range(len(self.layers_B)):
            x_b, loss = self.layers_B[i](x_b, freq_emb_b)
            self.loss += loss
        return x_a, x_b


# 双分支的Block Group,路由(模态内)+特征(模态间)的跨模态引导
class DualTransformerMoECrossGroup(nn.Module):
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

        # Version 2: 去雨不行啊
        # self.freq_guide_B2A=nn.Linear(freq_dim, freq_dim)
        # self.freq_guide_A2B=nn.Linear(freq_dim, freq_dim)

        # Version 3
        # self.freq_guide_B2A=nn.Linear(freq_dim, freq_dim)
        # self.freq_guide_A2B=nn.Linear(freq_dim, freq_dim)
        # self.freq_gamma_B2A=nn.Parameter()
        # self.freq_gamma_A2B=nn.Parameter()

        self.layers = nn.ModuleList([])
        for i in range(num_blocks):
            self.layers.append(
                TransformerMoECrossDualBlock(
                    dim, num_heads, ffn_expansion, bias, LayerNorm_type,
                    expert_layer=expert_layer, rank=rank, num_experts=num_experts, top_k=top_k,
                    stage_depth=stage_depth, freq_dim=freq_dim, complexity_scale=complexity_scale,
                    depth_type=depth_type, rank_type=rank_type, with_complexity=with_complexity
                )
            )

    def forward(self, x_a, x_b):
        self.loss = 0

        # TODO: 频率策略,1.直接跨模态相加;2.cat后mlp;3.使用余弦相似度判断频率相似是否需要互补
        freq_embed_x_a = self.freq_embed_A(x_a)  # Batch C
        freq_embed_x_b = self.freq_embed_B(x_b)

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

        # Version3

        for i in range(len(self.layers)):
            x_a, x_b = self.layers[i](x_a, x_b, freq_emb, freq_emb)
            # x_a, x_b = self.layers[i](x_a,x_b, freq_embed_x_a,freq_embed_x_b)
            self.loss += self.layers[i].loss

        return x_a, x_b
