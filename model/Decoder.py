import torch
from torch import nn
import math
from .ModuleUtils import TransformerBlock, Upsample
from .MoEBlock import (
    TransformerMoEBlock, FFTAttention, TransformerMoEGroup, FrequencyEmbedding,
    MoECrossModulationModule, MoECrossFusionModule, NormalExpert, TUM
)


class Cross_attention(nn.Module):
    def __init__(self, in_channel, n_head=1, norm_groups=16, use_tum=False):
        super().__init__()
        self.n_head = n_head
        self.norm_A = nn.GroupNorm(norm_groups, in_channel)
        self.norm_B = nn.GroupNorm(norm_groups, in_channel)
        self.qkv_A = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out_A = nn.Conv2d(in_channel, in_channel, 1)

        self.qkv_B = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out_B = nn.Conv2d(in_channel, in_channel, 1)
        self.tum = TUM(in_channel) if use_tum else None

    def forward(self, x_A, x_B):
        batch, channel, height, width = x_A.shape
        original_A, original_B = x_A, x_B

        n_head = self.n_head
        head_dim = channel // n_head

        x_A = self.norm_A(x_A)
        qkv_A = self.qkv_A(x_A).view(batch, n_head, head_dim * 3, height, width)
        query_A, key_A, value_A = qkv_A.chunk(3, dim=2)

        x_B = self.norm_B(x_B)
        qkv_B = self.qkv_B(x_B).view(batch, n_head, head_dim * 3, height, width)
        query_B, key_B, value_B = qkv_B.chunk(3, dim=2)

        attn_A = torch.einsum(
            "bnchw, bncyx -> bnhwyx", query_B, key_A
        ).contiguous() / math.sqrt(channel)
        attn_A = attn_A.view(batch, n_head, height, width, -1)
        attn_A = torch.softmax(attn_A, -1)
        attn_A = attn_A.view(batch, n_head, height, width, height, width)

        out_A = torch.einsum("bnhwyx, bncyx -> bnchw", attn_A, value_A).contiguous()
        residual_A = self.out_A(out_A.view(batch, channel, height, width))
        if self.tum is not None:
            beta_A = self.tum(original_A, original_B, residual_A, direction=0)
            # out_A = residual_A + x_A  # 原始残差写法
            beta_A = beta_A.view(-1, 1, 1, 1) if beta_A.ndim == 2 else beta_A
            out_A = x_A + beta_A * residual_A
        else:
            out_A = residual_A + x_A

        attn_B = torch.einsum(
            "bnchw, bncyx -> bnhwyx", query_A, key_B
        ).contiguous() / math.sqrt(channel)
        attn_B = attn_B.view(batch, n_head, height, width, -1)
        attn_B = torch.softmax(attn_B, -1)
        attn_B = attn_B.view(batch, n_head, height, width, height, width)

        out_B = torch.einsum("bnhwyx, bncyx -> bnchw", attn_B, value_B).contiguous()
        residual_B = self.out_B(out_B.view(batch, channel, height, width))
        if self.tum is not None:
            beta_B = self.tum(original_B, original_A, residual_B, direction=1)
            # out_B = residual_B + x_B  # 原始残差写法
            beta_B = beta_B.view(-1, 1, 1, 1) if beta_B.ndim == 2 else beta_B
            out_B = x_B + beta_B * residual_B
        else:
            out_B = residual_B + x_B

        return out_A, out_B


class Attention_spatial(nn.Module):
    def __init__(self, in_channel, n_head=1, norm_groups=16):
        super().__init__()

        self.n_head = n_head

        self.norm = nn.GroupNorm(norm_groups, in_channel)
        self.qkv = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out = nn.Conv2d(in_channel, in_channel, 1)

    def forward(self, input):
        batch, channel, height, width = input.shape
        n_head = self.n_head
        head_dim = channel // n_head
        norm = self.norm(input)
        qkv = self.qkv(norm).view(batch, n_head, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)
        attn = torch.einsum(
            "bnchw, bncyx -> bnhwyx", query, key
        ).contiguous() / math.sqrt(channel)
        attn = attn.view(batch, n_head, height, width, -1)
        attn = torch.softmax(attn, -1)
        attn = attn.view(batch, n_head, height, width, height, width)

        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value).contiguous()
        out = self.out(out.view(batch, channel, height, width))

        return out + input


class FeatureWiseAffine(nn.Module):
    def __init__(self, in_channels, out_channels, use_affine_level=True):
        super(FeatureWiseAffine, self).__init__()
        self.use_affine_level = use_affine_level
        self.MLP = nn.Sequential(
            nn.Linear(in_channels, in_channels * 2),
            nn.LeakyReLU(),
            nn.Linear(in_channels * 2, out_channels * (1 + self.use_affine_level))
        )

    def forward(self, x, text_embed):
        text_embed = text_embed.unsqueeze(1)
        batch = x.shape[0]
        if self.use_affine_level:
            gamma, beta = self.MLP(text_embed).view(batch, -1, 1, 1).chunk(2, dim=1)
            x = (1 + gamma) * x + beta
        return x


class Fusion_Embed(nn.Module):
    def __init__(self, embed_dim, bias=False):
        super(Fusion_Embed, self).__init__()

        self.fusion_proj = nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1, stride=1, bias=bias)

    def forward(self, x_A, x_B):
        x = torch.concat([x_A, x_B], dim=1)
        x = self.fusion_proj(x)
        return x


class BaseDecoder(nn.Module):
    def __init__(self, out_channels=3, dim=32, num_blocks=[2, 3, 3, 4], heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                 num_refinement_blocks=4,
                 bias=False,
                 LayerNorm_type='WithBias'):
        super(BaseDecoder, self).__init__()

        self.cross_attention = Cross_attention(dim * 2 ** 3)
        self.attention_spatial = Attention_spatial(dim * 2 ** 3)

        self.feature_fusion_4 = Fusion_Embed(embed_dim=dim * 2 ** 3)
        self.decoder_level4 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])

        self.feature_fusion_3 = Fusion_Embed(embed_dim=dim * 2 ** 2)
        self.up4_3 = Upsample(int(dim * 2 ** 3))  ## From Level 4 to Level 3
        self.reduce_chan_level3 = nn.Conv2d(int(dim * 2 ** 3), int(dim * 2 ** 2), kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.feature_fusion_2 = Fusion_Embed(embed_dim=dim * 2 ** 1)
        self.up3_2 = Upsample(int(dim * 2 ** 2))  ## From Level 3 to Level 2
        self.reduce_chan_level2 = nn.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.feature_fusion_1 = Fusion_Embed(embed_dim=dim)
        self.up2_1 = Upsample(int(dim * 2 ** 1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)
        self.decoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.refinement = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_refinement_blocks)])

        self.output = nn.Conv2d(int(dim * 2 ** 1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x_A, x_B):
        out_enc_level4_A, out_enc_level3_A, out_enc_level2_A, out_enc_level1_A = x_A
        out_enc_level4_B, out_enc_level3_B, out_enc_level2_B, out_enc_level1_B = x_B

        out_enc_level4_A, out_enc_level4_B = self.cross_attention(out_enc_level4_A, out_enc_level4_B)
        out_enc_level4 = self.feature_fusion_4(out_enc_level4_A, out_enc_level4_B)
        out_enc_level4 = self.attention_spatial(out_enc_level4)

        inp_dec_level4 = out_enc_level4
        out_dec_level4 = self.decoder_level4(inp_dec_level4)

        inp_dec_level3 = self.up4_3(out_dec_level4)

        out_enc_level3 = self.feature_fusion_3(out_enc_level3_A, out_enc_level3_B)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self.decoder_level3(inp_dec_level3)

        inp_dec_level2 = self.up3_2(out_dec_level3)

        out_enc_level2 = self.feature_fusion_2(out_enc_level2_A, out_enc_level2_B)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2)

        out_enc_level1 = self.feature_fusion_1(out_enc_level1_A, out_enc_level1_B)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        out_dec_level1 = self.decoder_level1(inp_dec_level1)
        out_dec_level1 = self.refinement(out_dec_level1)
        out_dec_level1 = self.output(out_dec_level1)

        return out_dec_level1


class PromptDecoder(nn.Module):
    def __init__(self, out_channels=3, dim=32, num_blocks=[2, 3, 3, 4], heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                 num_refinement_blocks=4,
                 bias=False,
                 LayerNorm_type='WithBias'):
        super(PromptDecoder, self).__init__()

        self.cross_attention = Cross_attention(dim * 2 ** 3)
        self.attention_spatial = Attention_spatial(dim * 2 ** 3)

        self.feature_fusion_4 = Fusion_Embed(embed_dim=dim * 2 ** 3)
        self.prompt_guidance_4 = FeatureWiseAffine(in_channels=768, out_channels=dim * 2 ** 3)
        self.decoder_level4 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])

        self.feature_fusion_3 = Fusion_Embed(embed_dim=dim * 2 ** 2)
        self.prompt_guidance_3 = FeatureWiseAffine(in_channels=768, out_channels=dim * 2 ** 2)
        self.up4_3 = Upsample(int(dim * 2 ** 3))  ## From Level 4 to Level 3
        self.reduce_chan_level3 = nn.Conv2d(int(dim * 2 ** 3), int(dim * 2 ** 2), kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.feature_fusion_2 = Fusion_Embed(embed_dim=dim * 2 ** 1)
        self.prompt_guidance_2 = FeatureWiseAffine(in_channels=768, out_channels=dim * 2 ** 1)
        self.up3_2 = Upsample(int(dim * 2 ** 2))  ## From Level 3 to Level 2
        self.reduce_chan_level2 = nn.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.feature_fusion_1 = Fusion_Embed(embed_dim=dim)
        self.prompt_guidance_1 = FeatureWiseAffine(in_channels=768, out_channels=dim)
        self.up2_1 = Upsample(int(dim * 2 ** 1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)
        self.decoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.refinement = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_refinement_blocks)])

        self.output = nn.Conv2d(int(dim * 2 ** 1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x_A, x_B):
        # b = inp_img_A.shape[0]
        # text_features = self.get_text_feature(text.expand(b, -1)).to(inp_img_A.dtype)
        text_features = None
        # text_features = imgfeature # 测试用,图像经过适配器得到的特征作为文本
        out_enc_level4_A, out_enc_level3_A, out_enc_level2_A, out_enc_level1_A = x_A
        out_enc_level4_B, out_enc_level3_B, out_enc_level2_B, out_enc_level1_B = x_B

        out_enc_level4_A, out_enc_level4_B = self.cross_attention(out_enc_level4_A, out_enc_level4_B)
        out_enc_level4 = self.feature_fusion_4(out_enc_level4_A, out_enc_level4_B)
        out_enc_level4 = self.attention_spatial(out_enc_level4)

        out_enc_level4 = self.prompt_guidance_4(out_enc_level4, text_features)

        inp_dec_level4 = out_enc_level4
        out_dec_level4 = self.decoder_level4(inp_dec_level4)

        inp_dec_level3 = self.up4_3(out_dec_level4)

        inp_dec_level3 = self.prompt_guidance_3(inp_dec_level3, text_features)

        out_enc_level3 = self.feature_fusion_3(out_enc_level3_A, out_enc_level3_B)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self.decoder_level3(inp_dec_level3)

        inp_dec_level2 = self.up3_2(out_dec_level3)

        inp_dec_level2 = self.prompt_guidance_2(inp_dec_level2, text_features)

        out_enc_level2 = self.feature_fusion_2(out_enc_level2_A, out_enc_level2_B)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2)

        inp_dec_level1 = self.prompt_guidance_1(inp_dec_level1, text_features)

        out_enc_level1 = self.feature_fusion_1(out_enc_level1_A, out_enc_level1_B)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        out_dec_level1 = self.decoder_level1(inp_dec_level1)
        out_dec_level1 = self.refinement(out_dec_level1)
        out_dec_level1 = self.output(out_dec_level1)

        return out_dec_level1


class MoEDecoder(nn.Module):
    def __init__(self,
                 out_channels=3,
                 dim=32,
                 levels: int = 4,
                 heads=[1, 2, 4, 8],
                 num_blocks=[2, 2, 2, 2],
                 ffn_expansion_factor=2,
                 num_refinement_blocks=4,
                 LayerNorm_type='WithBias',  ## Other option 'BiasFree'
                 bias=False,
                 rank=2,
                 num_experts=4,
                 depth_type="lin",
                 stage_depth=[1, 1, 1],
                 rank_type="spread",
                 topk=1,
                 expert_layer=FFTAttention,
                 with_complexity=True,
                 complexity_scale="max"):
        super(MoEDecoder, self).__init__()

        self.loss = None
        self.sum_num_dec_blocks = sum(num_blocks[:-1])  # MoE Block的个数

        ranks = [rank for i in range(levels)]
        freq_dim = int(dim * 2 ** 3)  # 最后一层作为频率引导

        self.cross_attention = Cross_attention(dim * 2 ** 3)
        self.attention_spatial = Attention_spatial(dim * 2 ** 3)
        self.feature_fusion_4 = Fusion_Embed(embed_dim=dim * 2 ** 3)

        self.freq_embed = FrequencyEmbedding(freq_dim)  # 频率引导

        self.feature_fusion_3 = Fusion_Embed(embed_dim=dim * 2 ** 2)
        self.up4_3 = Upsample(int(dim * 2 ** 3))  ## From Level 4 to Level 3
        self.reduce_chan_level3 = nn.Conv2d(int(dim * 2 ** 3), int(dim * 2 ** 2), kernel_size=1, bias=bias)
        self.decoder_level3 = TransformerMoEGroup(
            dim=int(dim * 2 ** 2),
            num_blocks=num_blocks[2],
            num_heads=heads[2],
            ffn_expansion=ffn_expansion_factor,
            LayerNorm_type=LayerNorm_type, bias=bias, expert_layer=expert_layer, freq_dim=freq_dim, with_complexity=with_complexity,
            rank=ranks[2], num_experts=num_experts, stage_depth=stage_depth[2], depth_type=depth_type, rank_type=rank_type, top_k=topk,
            complexity_scale=complexity_scale)

        self.feature_fusion_2 = Fusion_Embed(embed_dim=dim * 2 ** 1)
        self.up3_2 = Upsample(int(dim * 2 ** 2))  ## From Level 3 to Level 2
        self.reduce_chan_level2 = nn.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias)
        self.decoder_level2 = TransformerMoEGroup(
            dim=int(dim * 2 ** 1),
            num_blocks=num_blocks[1],
            num_heads=heads[1],
            ffn_expansion=ffn_expansion_factor,
            LayerNorm_type=LayerNorm_type, bias=bias, expert_layer=expert_layer, freq_dim=freq_dim, with_complexity=with_complexity,
            rank=ranks[1], num_experts=num_experts, stage_depth=stage_depth[1], depth_type=depth_type, rank_type=rank_type, top_k=topk,
            complexity_scale=complexity_scale)

        self.feature_fusion_1 = Fusion_Embed(embed_dim=dim)
        self.up2_1 = Upsample(int(dim * 2 ** 1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)
        self.decoder_level1 = TransformerMoEGroup(
            dim=int(dim * 2 ** 1),
            num_blocks=num_blocks[0],
            num_heads=heads[0],
            ffn_expansion=ffn_expansion_factor,
            LayerNorm_type=LayerNorm_type, bias=bias, expert_layer=expert_layer, freq_dim=freq_dim, with_complexity=with_complexity,
            rank=ranks[0], num_experts=num_experts, stage_depth=stage_depth[0], depth_type=depth_type, rank_type=rank_type, top_k=topk,
            complexity_scale=complexity_scale)

        self.refinement = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_refinement_blocks)])

        self.output = nn.Conv2d(int(dim * 2 ** 1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x_A, x_B):
        self.loss = 0

        out_enc_level4_A, out_enc_level3_A, out_enc_level2_A, out_enc_level1_A = x_A
        out_enc_level4_B, out_enc_level3_B, out_enc_level2_B, out_enc_level1_B = x_B

        out_enc_level4_A, out_enc_level4_B = self.cross_attention(out_enc_level4_A, out_enc_level4_B)
        out_enc_level4 = self.feature_fusion_4(out_enc_level4_A, out_enc_level4_B)
        out_enc_level4 = self.attention_spatial(out_enc_level4)

        freq_emb = self.freq_embed(out_enc_level4)

        inp_dec_level3 = self.up4_3(out_enc_level4)

        out_enc_level3 = self.feature_fusion_3(out_enc_level3_A, out_enc_level3_B)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self.decoder_level3(inp_dec_level3, freq_emb)
        self.loss += self.decoder_level3.loss

        inp_dec_level2 = self.up3_2(out_dec_level3)

        out_enc_level2 = self.feature_fusion_2(out_enc_level2_A, out_enc_level2_B)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2, freq_emb)
        self.loss += self.decoder_level2.loss

        inp_dec_level1 = self.up2_1(out_dec_level2)

        out_enc_level1 = self.feature_fusion_1(out_enc_level1_A, out_enc_level1_B)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        out_dec_level1 = self.decoder_level1(inp_dec_level1, freq_emb)
        self.loss += self.decoder_level1.loss

        out_dec_level1 = self.refinement(out_dec_level1)

        out_dec_level1 = self.output(out_dec_level1)

        self.loss /= self.sum_num_dec_blocks

        return out_dec_level1


# 简单卷积MoE作为调制参数生成(仿射变换参数),引入频率路由引导,参考TC-MoA
class MoEModulateDecoder(nn.Module):
    def __init__(self, out_channels=3, dim=32, num_blocks=[2, 3, 3, 4], heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                 num_refinement_blocks=4,
                 bias=False,
                 LayerNorm_type='WithBias'):
        super(MoEModulateDecoder, self).__init__()

    def forward(self, x):
        pass


# Decoder对提取到的红外和可见光特征进行MoE交叉融合,再送入Block中恢复
class MoECrossModulateDecoder(nn.Module):
    def __init__(self,
                 out_channels=3,
                 dim=32,
                 levels: int = 4,
                 heads=[1, 2, 4, 8],
                 num_blocks=[2, 2, 2, 2],
                 ffn_expansion_factor=2,
                 num_refinement_blocks=4,
                 LayerNorm_type='WithBias',  ## Other option 'BiasFree'
                 bias=False,
                 rank=2,
                 num_experts=4,
                 depth_type="lin",
                 stage_depth=[1, 1, 1],
                 rank_type="spread",
                 topk=1,
                 expert_layer=FFTAttention,
                 with_complexity=True,
                 complexity_scale="max"):
        super(MoECrossModulateDecoder, self).__init__()
        # TODO: 其它调制是放在Decoder upsample/block之后,而不是encoder特征调制+融合,有些不同
        # TODO: 考虑modulation 3/4层;考虑encoder和decoder特征直接相加而非cat
        # TODO: 频率引导,使用Encoder最底层,还是Encoder每一层的,考虑显存占用
        self.loss = None
        self.sum_num_moe_blocks = 4 * 3  # MoE Block的个数

        ranks = [rank for i in range(levels)]
        # freq_dim = int(dim * 2 ** 3)  # 最后一层作为频率引导

        self.cross_attention = Cross_attention(dim * 2 ** 3)
        self.feature_fusion_4 = Fusion_Embed(embed_dim=dim * 2 ** 3)
        self.attention_spatial = Attention_spatial(dim * 2 ** 3)
        self.decoder_level4 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])

        self.freq_embed_a_3 = FrequencyEmbedding(int(dim * 2 ** 2))  # 频率引导
        self.freq_embed_b_3 = FrequencyEmbedding(int(dim * 2 ** 2))  # 频率引导
        self.moe_cross_modulation_fusion_3 = MoECrossModulationModule(dim=int(dim * 2 ** 2),
                                                                      num_heads=heads[2],
                                                                      bias=bias,
                                                                      LayerNorm_type=LayerNorm_type, expert_layer=expert_layer, freq_dim=int(dim * 2 ** 2),
                                                                      with_complexity=with_complexity,
                                                                      rank=ranks[2], num_experts=num_experts, stage_depth=stage_depth[2], depth_type=depth_type,
                                                                      rank_type=rank_type, top_k=topk,
                                                                      complexity_scale=complexity_scale)
        self.up4_3 = Upsample(int(dim * 2 ** 3))  ## From Level 4 to Level 3
        # TODO:cat换成相加,去掉
        self.reduce_chan_level3 = nn.Conv2d(int(dim * 2 ** 3), int(dim * 2 ** 2), kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.freq_embed_a_2 = FrequencyEmbedding(int(dim * 2 ** 1))  # 频率引导
        self.freq_embed_b_2 = FrequencyEmbedding(int(dim * 2 ** 1))  # 频率引导
        self.moe_cross_modulation_fusion_2 = MoECrossModulationModule(dim=int(dim * 2 ** 1),
                                                                      num_heads=heads[1],
                                                                      bias=bias,
                                                                      LayerNorm_type=LayerNorm_type, expert_layer=expert_layer, freq_dim=int(dim * 2 ** 1),
                                                                      with_complexity=with_complexity,
                                                                      rank=ranks[1], num_experts=num_experts, stage_depth=stage_depth[1], depth_type=depth_type,
                                                                      rank_type=rank_type, top_k=topk,
                                                                      complexity_scale=complexity_scale)
        self.up3_2 = Upsample(int(dim * 2 ** 2))  ## From Level 3 to Level 2
        # TODO:cat换成相加,去掉
        self.reduce_chan_level2 = nn.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.freq_embed_a_1 = FrequencyEmbedding(int(dim))  # 频率引导
        self.freq_embed_b_1 = FrequencyEmbedding(int(dim))  # 频率引导
        self.moe_cross_modulation_fusion_1 = MoECrossModulationModule(dim=int(dim),
                                                                      num_heads=heads[0],
                                                                      bias=bias,
                                                                      LayerNorm_type=LayerNorm_type, expert_layer=expert_layer, freq_dim=int(dim),
                                                                      with_complexity=with_complexity,
                                                                      rank=ranks[0], num_experts=num_experts, stage_depth=stage_depth[0], depth_type=depth_type,
                                                                      rank_type=rank_type, top_k=topk,
                                                                      complexity_scale=complexity_scale)
        self.up2_1 = Upsample(int(dim * 2 ** 1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)
        # TODO:cat换成相加,dim维度**1变为**0
        self.decoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.refinement = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_refinement_blocks)])

        self.output = nn.Conv2d(int(dim * 2 ** 1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x_A, x_B):
        self.loss = 0
        out_enc_level4_A, out_enc_level3_A, out_enc_level2_A, out_enc_level1_A = x_A
        out_enc_level4_B, out_enc_level3_B, out_enc_level2_B, out_enc_level1_B = x_B

        out_enc_level4_A, out_enc_level4_B = self.cross_attention(out_enc_level4_A, out_enc_level4_B)
        out_enc_level4 = self.feature_fusion_4(out_enc_level4_A, out_enc_level4_B)
        out_enc_level4 = self.attention_spatial(out_enc_level4)

        inp_dec_level4 = out_enc_level4
        out_dec_level4 = self.decoder_level4(inp_dec_level4)

        inp_dec_level3 = self.up4_3(out_dec_level4)

        x_freq_emb = self.freq_embed_a_3(out_enc_level3_A)
        y_freq_emb = self.freq_embed_b_3(out_enc_level3_B)
        out_enc_level3 = self.moe_cross_modulation_fusion_3(out_enc_level3_A, out_enc_level3_B, x_freq_emb, y_freq_emb)
        # TODO:直接换成相加
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        # inp_dec_level3 = inp_dec_level3 + out_enc_level3
        out_dec_level3 = self.decoder_level3(inp_dec_level3)
        self.loss += self.moe_cross_modulation_fusion_3.loss

        inp_dec_level2 = self.up3_2(out_dec_level3)

        x_freq_emb = self.freq_embed_a_2(out_enc_level2_A)
        y_freq_emb = self.freq_embed_b_2(out_enc_level2_B)
        out_enc_level2 = self.moe_cross_modulation_fusion_2(out_enc_level2_A, out_enc_level2_B, x_freq_emb, y_freq_emb)
        # TODO:直接换成相加
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        # inp_dec_level2 = inp_dec_level2 + out_enc_level2
        out_dec_level2 = self.decoder_level2(inp_dec_level2)
        self.loss += self.moe_cross_modulation_fusion_2.loss

        inp_dec_level1 = self.up2_1(out_dec_level2)

        x_freq_emb = self.freq_embed_a_1(out_enc_level1_A)
        y_freq_emb = self.freq_embed_b_1(out_enc_level1_B)
        out_enc_level1 = self.moe_cross_modulation_fusion_1(out_enc_level1_A, out_enc_level1_B, x_freq_emb, y_freq_emb)
        # TODO:直接换成相加
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        # inp_dec_level1 = inp_dec_level1 + out_enc_level1
        out_dec_level1 = self.decoder_level1(inp_dec_level1)
        out_dec_level1 = self.refinement(out_dec_level1)
        out_dec_level1 = self.output(out_dec_level1)
        self.loss += self.moe_cross_modulation_fusion_1.loss

        self.loss /= self.sum_num_moe_blocks
        return out_dec_level1


# Decoder对提取到的红外和可见光特征进行MoE交叉融合,再送入Block中恢复
# 与MoECrossModulateDecoder调制不同,这个相对于BaseDecoder只是使用MoE的cross attention fusion
class MoECrossFusionDecoder(nn.Module):
    def __init__(self,
                 out_channels=3,
                 dim=32,
                 levels: int = 4,
                 heads=[1, 2, 4, 8],
                 num_blocks=[2, 2, 2, 2],
                 ffn_expansion_factor=2,
                 num_refinement_blocks=4,
                 LayerNorm_type='WithBias',  ## Other option 'BiasFree'
                 bias=False,
                 rank=2,
                 num_experts=4,
                 depth_type="lin",
                 stage_depth=[1, 1, 1],
                 rank_type="spread",
                 topk=1,
                 expert_layer=FFTAttention,
                 # expert_layer=NormalExpert,
                 with_complexity=True,
                 complexity_scale="max"):
        super(MoECrossFusionDecoder, self).__init__()
        # TODO: 其它调制是放在Decoder upsample/block之后,而不是encoder特征调制+融合,有些不同
        # TODO: 考虑modulation 3/4层;考虑encoder和decoder特征直接相加而非cat
        # TODO: 频率引导,使用Encoder最底层,还是Encoder每一层的,考虑显存占用
        self.loss = None
        self.sum_num_moe_blocks = 2 * 3  # MoE Block的个数

        ranks = [rank for i in range(levels)]
        # freq_dim = int(dim * 2 ** 3)  # 最后一层作为频率引导

        # 最深层普通跨注意力残差也使用双向软 TUM。
        self.cross_attention = Cross_attention(dim * 2 ** 3, use_tum=True)
        self.feature_fusion_4 = Fusion_Embed(embed_dim=dim * 2 ** 3)
        self.attention_spatial = Attention_spatial(dim * 2 ** 3)
        self.decoder_level4 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])

        self.freq_embed_a_3 = FrequencyEmbedding(int(dim * 2 ** 2))  # 频率引导
        self.freq_embed_b_3 = FrequencyEmbedding(int(dim * 2 ** 2))  # 频率引导
        self.moe_cross_modulation_fusion_3 = MoECrossFusionModule(dim=int(dim * 2 ** 2),
                                                                      num_heads=heads[2],
                                                                      bias=bias,
                                                                      LayerNorm_type=LayerNorm_type, expert_layer=expert_layer, freq_dim=int(dim * 2 ** 2),
                                                                      with_complexity=with_complexity,
                                                                      rank=ranks[2], num_experts=num_experts, stage_depth=stage_depth[2], depth_type=depth_type,
                                                                      rank_type=rank_type, top_k=topk,
                                                                      complexity_scale=complexity_scale)
        self.up4_3 = Upsample(int(dim * 2 ** 3))  ## From Level 4 to Level 3
        # TODO:cat换成相加,去掉
        self.reduce_chan_level3 = nn.Conv2d(int(dim * 2 ** 3), int(dim * 2 ** 2), kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.freq_embed_a_2 = FrequencyEmbedding(int(dim * 2 ** 1))  # 频率引导
        self.freq_embed_b_2 = FrequencyEmbedding(int(dim * 2 ** 1))  # 频率引导
        self.moe_cross_modulation_fusion_2 = MoECrossFusionModule(dim=int(dim * 2 ** 1),
                                                                      num_heads=heads[1],
                                                                      bias=bias,
                                                                      LayerNorm_type=LayerNorm_type, expert_layer=expert_layer, freq_dim=int(dim * 2 ** 1),
                                                                      with_complexity=with_complexity,
                                                                      rank=ranks[1], num_experts=num_experts, stage_depth=stage_depth[1], depth_type=depth_type,
                                                                      rank_type=rank_type, top_k=topk,
                                                                      complexity_scale=complexity_scale)
        self.up3_2 = Upsample(int(dim * 2 ** 2))  ## From Level 3 to Level 2
        # TODO:cat换成相加,去掉
        self.reduce_chan_level2 = nn.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.freq_embed_a_1 = FrequencyEmbedding(int(dim))  # 频率引导
        self.freq_embed_b_1 = FrequencyEmbedding(int(dim))  # 频率引导
        self.moe_cross_modulation_fusion_1 = MoECrossFusionModule(dim=int(dim),
                                                                      num_heads=heads[0],
                                                                      bias=bias,
                                                                      LayerNorm_type=LayerNorm_type, expert_layer=expert_layer, freq_dim=int(dim),
                                                                      with_complexity=with_complexity,
                                                                      rank=ranks[0], num_experts=num_experts, stage_depth=stage_depth[0], depth_type=depth_type,
                                                                      rank_type=rank_type, top_k=topk,
                                                                      complexity_scale=complexity_scale)
        self.up2_1 = Upsample(int(dim * 2 ** 1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)
        # TODO:cat换成相加,dim维度**1变为**0
        self.decoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.refinement = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_refinement_blocks)])

        self.output = nn.Conv2d(int(dim * 2 ** 1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x_A, x_B):
        self.loss = 0
        out_enc_level4_A, out_enc_level3_A, out_enc_level2_A, out_enc_level1_A = x_A
        out_enc_level4_B, out_enc_level3_B, out_enc_level2_B, out_enc_level1_B = x_B

        out_enc_level4_A, out_enc_level4_B = self.cross_attention(out_enc_level4_A, out_enc_level4_B)
        tum_balance_loss = self.cross_attention.tum.loss
        out_enc_level4 = self.feature_fusion_4(out_enc_level4_A, out_enc_level4_B)
        out_enc_level4 = self.attention_spatial(out_enc_level4)

        inp_dec_level4 = out_enc_level4
        out_dec_level4 = self.decoder_level4(inp_dec_level4)

        inp_dec_level3 = self.up4_3(out_dec_level4)

        x_freq_emb = self.freq_embed_a_3(out_enc_level3_A)
        y_freq_emb = self.freq_embed_b_3(out_enc_level3_B)
        out_enc_level3 = self.moe_cross_modulation_fusion_3(out_enc_level3_A, out_enc_level3_B, x_freq_emb, y_freq_emb)
        tum_balance_loss = tum_balance_loss + self.moe_cross_modulation_fusion_3.tum.loss
        # TODO:直接换成相加
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        # inp_dec_level3 = inp_dec_level3 + out_enc_level3
        out_dec_level3 = self.decoder_level3(inp_dec_level3)
        self.loss += self.moe_cross_modulation_fusion_3.loss

        inp_dec_level2 = self.up3_2(out_dec_level3)

        x_freq_emb = self.freq_embed_a_2(out_enc_level2_A)
        y_freq_emb = self.freq_embed_b_2(out_enc_level2_B)
        out_enc_level2 = self.moe_cross_modulation_fusion_2(out_enc_level2_A, out_enc_level2_B, x_freq_emb, y_freq_emb)
        tum_balance_loss = tum_balance_loss + self.moe_cross_modulation_fusion_2.tum.loss
        # TODO:直接换成相加
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        # inp_dec_level2 = inp_dec_level2 + out_enc_level2
        out_dec_level2 = self.decoder_level2(inp_dec_level2)
        self.loss += self.moe_cross_modulation_fusion_2.loss

        inp_dec_level1 = self.up2_1(out_dec_level2)

        x_freq_emb = self.freq_embed_a_1(out_enc_level1_A)
        y_freq_emb = self.freq_embed_b_1(out_enc_level1_B)
        out_enc_level1 = self.moe_cross_modulation_fusion_1(out_enc_level1_A, out_enc_level1_B, x_freq_emb, y_freq_emb)
        tum_balance_loss = tum_balance_loss + self.moe_cross_modulation_fusion_1.tum.loss
        # TODO:直接换成相加
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        # inp_dec_level1 = inp_dec_level1 + out_enc_level1
        out_dec_level1 = self.decoder_level1(inp_dec_level1)
        out_dec_level1 = self.refinement(out_dec_level1)
        out_dec_level1 = self.output(out_dec_level1)
        self.loss += self.moe_cross_modulation_fusion_1.loss

        self.loss /= self.sum_num_moe_blocks
        # Average the four bidirectional TUM balance terms separately from base MoE losses.
        self.loss += tum_balance_loss / 8

        return out_dec_level1
