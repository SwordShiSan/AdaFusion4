import torch
from torch import nn
import torch.nn.functional as F
from .ModuleUtils import OverlapPatchEmbed, TransformerBlock, Downsample
from .MoEBlock import DualTransformerMoEGroup, FFTAttention, DualTransformerMoECrossGroup, NormalExpert


class CBAM(nn.Module):

    def __init__(self, n_channels_in, reduction_ratio, kernel_size):
        super(CBAM, self).__init__()
        self.n_channels_in = n_channels_in
        self.reduction_ratio = reduction_ratio
        self.kernel_size = kernel_size

        self.channel_attention = ChannelAttention(n_channels_in, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, f):
        chan_att = self.channel_attention(f)
        # print(chan_att.size())
        fp = chan_att * f
        # print(fp.size())
        spat_att = self.spatial_attention(fp)
        # print(spat_att.size())
        fpp = spat_att * fp
        # print(fpp.size())
        return fpp


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size):
        super(SpatialAttention, self).__init__()
        self.kernel_size = kernel_size

        assert kernel_size % 2 == 1, "Odd kernel size required"
        self.conv = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=kernel_size,
                              padding=int((kernel_size - 1) / 2))
        # batchnorm

    def forward(self, x):
        max_pool = self.agg_channel(x, "max")
        avg_pool = self.agg_channel(x, "avg")
        pool = torch.cat([max_pool, avg_pool], dim=1)
        conv = self.conv(pool)
        conv = conv.repeat(1, x.size()[1], 1, 1)
        att = torch.sigmoid(conv)
        return att

    def agg_channel(self, x, pool="max"):
        b, c, h, w = x.size()
        x = x.view(b, c, h * w)
        x = x.permute(0, 2, 1)
        if pool == "max":
            x = F.max_pool1d(x, c)
        elif pool == "avg":
            x = F.avg_pool1d(x, c)
        x = x.permute(0, 2, 1)
        x = x.view(b, 1, h, w)
        return x


class ChannelAttention(nn.Module):
    def __init__(self, n_channels_in, reduction_ratio):
        super(ChannelAttention, self).__init__()
        self.n_channels_in = n_channels_in
        self.reduction_ratio = reduction_ratio
        self.middle_layer_size = int(self.n_channels_in / float(self.reduction_ratio))

        self.bottleneck = nn.Sequential(
            nn.Linear(self.n_channels_in, self.middle_layer_size),
            nn.ReLU(),
            nn.Linear(self.middle_layer_size, self.n_channels_in)
        )

    def forward(self, x):
        kernel = (x.size()[2], x.size()[3])
        avg_pool = F.avg_pool2d(x, kernel)
        max_pool = F.max_pool2d(x, kernel)

        avg_pool = avg_pool.view(avg_pool.size()[0], -1)
        max_pool = max_pool.view(max_pool.size()[0], -1)

        avg_pool_bck = self.bottleneck(avg_pool)
        max_pool_bck = self.bottleneck(max_pool)

        pool_sum = avg_pool_bck + max_pool_bck

        sig_pool = torch.sigmoid(pool_sum)
        sig_pool = sig_pool.unsqueeze(2).unsqueeze(3)

        out = sig_pool.repeat(1, 1, kernel[0], kernel[1])
        return out


class BaseEncoder(nn.Module):
    def __init__(self, inp_channels=3, dim=32, num_blocks=[2, 3, 3, 4], heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                 bias=False,
                 LayerNorm_type='WithBias'):
        super(BaseEncoder, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.encoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                             LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.down1_2 = Downsample(dim)  ## From Level 1 to Level 2
        self.encoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.down2_3 = Downsample(int(dim * 2 ** 1))  ## From Level 2 to Level 3
        self.encoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.down3_4 = Downsample(int(dim * 2 ** 2))  ## From Level 3 to Level 4
        self.encoder_level4 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])

        self.CBAM_level4 = CBAM(n_channels_in=int(dim * 2 ** 3), reduction_ratio=16, kernel_size=7)
        self.CBAM_level3 = CBAM(n_channels_in=int(dim * 2 ** 2), reduction_ratio=16, kernel_size=7)
        self.CBAM_level2 = CBAM(n_channels_in=int(dim * 2 ** 1), reduction_ratio=16, kernel_size=7)

    def forward(self, inp_img):
        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(inp_enc_level3)

        inp_enc_level4 = self.down3_4(out_enc_level3)
        out_enc_level4 = self.encoder_level4(inp_enc_level4)

        out_enc_level4 = self.CBAM_level4(out_enc_level4)
        out_enc_level3 = self.CBAM_level3(out_enc_level3)
        out_enc_level2 = self.CBAM_level2(out_enc_level2)

        return out_enc_level4, out_enc_level3, out_enc_level2, out_enc_level1


'''
在Encoder的Block中添加MoE,并跨模态互补路由信息(替代freq embed)
'''


class DualMoEEncoder(nn.Module):
    def __init__(self,
                 inp_A_channels=3,
                 inp_B_channels=3,
                 dim=32,
                 levels: int = 4,
                 heads=[1, 2, 4, 8],
                 num_blocks=[2, 2, 2, 2],
                 ffn_expansion_factor=2,
                 LayerNorm_type='WithBias',  ## Other option 'BiasFree'
                 bias=False,
                 rank=2,
                 num_experts=4,
                 depth_type="lin",
                 stage_depth=[1, 1, 1, 1],
                 rank_type="spread",
                 topk=1,
                 expert_layer=FFTAttention,
                 # expert_layer=NormalExpert,
                 with_complexity=True,
                 complexity_scale="max"):
        super(DualMoEEncoder, self).__init__()

        self.loss = None
        self.sum_num_enc_blocks = 2 * sum(num_blocks)  # MoE Block的个数
        ranks = [rank for _ in range(levels)]

        self.patch_embed_A = OverlapPatchEmbed(inp_A_channels, dim)
        self.patch_embed_B = OverlapPatchEmbed(inp_B_channels, dim)

        self.encoder_level1 = DualTransformerMoEGroup(
            dim=int(dim),
            num_blocks=num_blocks[0],
            num_heads=heads[0],
            ffn_expansion=ffn_expansion_factor,
            LayerNorm_type=LayerNorm_type, bias=bias, expert_layer=expert_layer, freq_dim=int(dim), with_complexity=with_complexity,
            rank=ranks[0], num_experts=num_experts, stage_depth=stage_depth[0], depth_type=depth_type, rank_type=rank_type, top_k=topk,
            complexity_scale=complexity_scale
        )

        self.down1_2_A = Downsample(dim)  ## From Level 1 to Level 2
        self.down1_2_B = Downsample(dim)  ## From Level 1 to Level 2
        self.encoder_level2 = DualTransformerMoEGroup(
            dim=int(dim * 2 ** 1),
            num_blocks=num_blocks[1],
            num_heads=heads[1],
            ffn_expansion=ffn_expansion_factor,
            LayerNorm_type=LayerNorm_type, bias=bias, expert_layer=expert_layer, freq_dim=int(dim * 2 ** 1), with_complexity=with_complexity,
            rank=ranks[1], num_experts=num_experts, stage_depth=stage_depth[1], depth_type=depth_type, rank_type=rank_type, top_k=topk,
            complexity_scale=complexity_scale
        )

        self.down2_3_A = Downsample(int(dim * 2 ** 1))  ## From Level 2 to Level 3
        self.down2_3_B = Downsample(int(dim * 2 ** 1))  ## From Level 2 to Level 3
        self.encoder_level3 = DualTransformerMoEGroup(
            dim=int(dim * 2 ** 2),
            num_blocks=num_blocks[2],
            num_heads=heads[2],
            ffn_expansion=ffn_expansion_factor,
            LayerNorm_type=LayerNorm_type, bias=bias, expert_layer=expert_layer, freq_dim=int(dim * 2 ** 2), with_complexity=with_complexity,
            rank=ranks[2], num_experts=num_experts, stage_depth=stage_depth[2], depth_type=depth_type, rank_type=rank_type, top_k=topk,
            complexity_scale=complexity_scale
        )

        self.down3_4_A = Downsample(int(dim * 2 ** 2))  ## From Level 3 to Level 4
        self.down3_4_B = Downsample(int(dim * 2 ** 2))  ## From Level 3 to Level 4
        self.encoder_level4 = DualTransformerMoEGroup(
            dim=int(dim * 2 ** 3),
            num_blocks=num_blocks[3],
            num_heads=heads[3],
            ffn_expansion=ffn_expansion_factor,
            LayerNorm_type=LayerNorm_type, bias=bias, expert_layer=expert_layer, freq_dim=int(dim * 2 ** 3), with_complexity=with_complexity,
            rank=ranks[3], num_experts=num_experts, stage_depth=stage_depth[3], depth_type=depth_type, rank_type=rank_type, top_k=topk,
            complexity_scale=complexity_scale
        )

        self.CBAM_level4_A = CBAM(n_channels_in=int(dim * 2 ** 3), reduction_ratio=16, kernel_size=7)
        self.CBAM_level3_A = CBAM(n_channels_in=int(dim * 2 ** 2), reduction_ratio=16, kernel_size=7)
        self.CBAM_level2_A = CBAM(n_channels_in=int(dim * 2 ** 1), reduction_ratio=16, kernel_size=7)

        self.CBAM_level4_B = CBAM(n_channels_in=int(dim * 2 ** 3), reduction_ratio=16, kernel_size=7)
        self.CBAM_level3_B = CBAM(n_channels_in=int(dim * 2 ** 2), reduction_ratio=16, kernel_size=7)
        self.CBAM_level2_B = CBAM(n_channels_in=int(dim * 2 ** 1), reduction_ratio=16, kernel_size=7)

    def forward(self, inp_img_A, inp_img_B):
        self.loss = 0

        inp_enc_level1_A = self.patch_embed_A(inp_img_A)
        inp_enc_level1_B = self.patch_embed_B(inp_img_B)

        out_enc_level1_A, out_enc_level1_B = self.encoder_level1(inp_enc_level1_A, inp_enc_level1_B)
        self.loss += self.encoder_level1.loss

        inp_enc_level2_A = self.down1_2_A(out_enc_level1_A)
        inp_enc_level2_B = self.down1_2_B(out_enc_level1_B)
        out_enc_level2_A, out_enc_level2_B = self.encoder_level2(inp_enc_level2_A, inp_enc_level2_B)
        self.loss += self.encoder_level2.loss

        inp_enc_level3_A = self.down2_3_A(out_enc_level2_A)
        inp_enc_level3_B = self.down2_3_B(out_enc_level2_B)
        out_enc_level3_A, out_enc_level3_B = self.encoder_level3(inp_enc_level3_A, inp_enc_level3_B)
        self.loss += self.encoder_level3.loss

        inp_enc_level4_A = self.down3_4_A(out_enc_level3_A)
        inp_enc_level4_B = self.down3_4_B(out_enc_level3_B)
        out_enc_level4_A, out_enc_level4_B = self.encoder_level4(inp_enc_level4_A, inp_enc_level4_B)
        self.loss += self.encoder_level4.loss

        out_enc_level4_A = self.CBAM_level4_A(out_enc_level4_A)
        out_enc_level3_A = self.CBAM_level3_A(out_enc_level3_A)
        out_enc_level2_A = self.CBAM_level2_A(out_enc_level2_A)

        out_enc_level4_B = self.CBAM_level4_B(out_enc_level4_B)
        out_enc_level3_B = self.CBAM_level3_B(out_enc_level3_B)
        out_enc_level2_B = self.CBAM_level2_B(out_enc_level2_B)

        self.loss /= self.sum_num_enc_blocks

        return [out_enc_level4_A, out_enc_level3_A, out_enc_level2_A, out_enc_level1_A], \
            [out_enc_level4_B, out_enc_level3_B, out_enc_level2_B, out_enc_level1_B]


class DualMoECrossEncoder(nn.Module):
    def __init__(self,
                 inp_A_channels=3,
                 inp_B_channels=3,
                 dim=32,
                 levels: int = 4,
                 heads=[1, 2, 4, 8],
                 num_blocks=[2, 2, 2, 2],
                 ffn_expansion_factor=2,
                 LayerNorm_type='WithBias',  ## Other option 'BiasFree'
                 bias=False,
                 rank=2,
                 num_experts=4,
                 depth_type="lin",
                 stage_depth=[1, 1, 1, 1],
                 rank_type="spread",
                 topk=1,
                 expert_layer=FFTAttention,
                 with_complexity=True,
                 complexity_scale="max"):
        super(DualMoECrossEncoder, self).__init__()

        self.loss = None
        self.sum_num_enc_blocks = 4 * sum(num_blocks)  # MoE Block的个数
        ranks = [rank for _ in range(levels)]

        self.patch_embed_A = OverlapPatchEmbed(inp_A_channels, dim)
        self.patch_embed_B = OverlapPatchEmbed(inp_B_channels, dim)

        self.encoder_level1 = DualTransformerMoECrossGroup(
            dim=int(dim),
            num_blocks=num_blocks[0],
            num_heads=heads[0],
            ffn_expansion=ffn_expansion_factor,
            LayerNorm_type=LayerNorm_type, bias=bias, expert_layer=expert_layer, freq_dim=int(dim), with_complexity=with_complexity,
            rank=ranks[0], num_experts=num_experts, stage_depth=stage_depth[0], depth_type=depth_type, rank_type=rank_type, top_k=topk,
            complexity_scale=complexity_scale
        )

        self.down1_2_A = Downsample(dim)  ## From Level 1 to Level 2
        self.down1_2_B = Downsample(dim)  ## From Level 1 to Level 2
        self.encoder_level2 = DualTransformerMoECrossGroup(
            dim=int(dim * 2 ** 1),
            num_blocks=num_blocks[1],
            num_heads=heads[1],
            ffn_expansion=ffn_expansion_factor,
            LayerNorm_type=LayerNorm_type, bias=bias, expert_layer=expert_layer, freq_dim=int(dim * 2 ** 1), with_complexity=with_complexity,
            rank=ranks[1], num_experts=num_experts, stage_depth=stage_depth[1], depth_type=depth_type, rank_type=rank_type, top_k=topk,
            complexity_scale=complexity_scale
        )

        self.down2_3_A = Downsample(int(dim * 2 ** 1))  ## From Level 2 to Level 3
        self.down2_3_B = Downsample(int(dim * 2 ** 1))  ## From Level 2 to Level 3
        self.encoder_level3 = DualTransformerMoECrossGroup(
            dim=int(dim * 2 ** 2),
            num_blocks=num_blocks[2],
            num_heads=heads[2],
            ffn_expansion=ffn_expansion_factor,
            LayerNorm_type=LayerNorm_type, bias=bias, expert_layer=expert_layer, freq_dim=int(dim * 2 ** 2), with_complexity=with_complexity,
            rank=ranks[2], num_experts=num_experts, stage_depth=stage_depth[2], depth_type=depth_type, rank_type=rank_type, top_k=topk,
            complexity_scale=complexity_scale
        )

        self.down3_4_A = Downsample(int(dim * 2 ** 2))  ## From Level 3 to Level 4
        self.down3_4_B = Downsample(int(dim * 2 ** 2))  ## From Level 3 to Level 4
        self.encoder_level4 = DualTransformerMoECrossGroup(
            dim=int(dim * 2 ** 3),
            num_blocks=num_blocks[3],
            num_heads=heads[3],
            ffn_expansion=ffn_expansion_factor,
            LayerNorm_type=LayerNorm_type, bias=bias, expert_layer=expert_layer, freq_dim=int(dim * 2 ** 3), with_complexity=with_complexity,
            rank=ranks[3], num_experts=num_experts, stage_depth=stage_depth[3], depth_type=depth_type, rank_type=rank_type, top_k=topk,
            complexity_scale=complexity_scale
        )

        self.CBAM_level4_A = CBAM(n_channels_in=int(dim * 2 ** 3), reduction_ratio=16, kernel_size=7)
        self.CBAM_level3_A = CBAM(n_channels_in=int(dim * 2 ** 2), reduction_ratio=16, kernel_size=7)
        self.CBAM_level2_A = CBAM(n_channels_in=int(dim * 2 ** 1), reduction_ratio=16, kernel_size=7)

        self.CBAM_level4_B = CBAM(n_channels_in=int(dim * 2 ** 3), reduction_ratio=16, kernel_size=7)
        self.CBAM_level3_B = CBAM(n_channels_in=int(dim * 2 ** 2), reduction_ratio=16, kernel_size=7)
        self.CBAM_level2_B = CBAM(n_channels_in=int(dim * 2 ** 1), reduction_ratio=16, kernel_size=7)

    def forward(self, inp_img_A, inp_img_B):
        self.loss = 0

        inp_enc_level1_A = self.patch_embed_A(inp_img_A)
        inp_enc_level1_B = self.patch_embed_B(inp_img_B)

        out_enc_level1_A, out_enc_level1_B = self.encoder_level1(inp_enc_level1_A, inp_enc_level1_B)
        self.loss += self.encoder_level1.loss

        inp_enc_level2_A = self.down1_2_A(out_enc_level1_A)
        inp_enc_level2_B = self.down1_2_B(out_enc_level1_B)
        out_enc_level2_A, out_enc_level2_B = self.encoder_level2(inp_enc_level2_A, inp_enc_level2_B)
        self.loss += self.encoder_level2.loss

        inp_enc_level3_A = self.down2_3_A(out_enc_level2_A)
        inp_enc_level3_B = self.down2_3_B(out_enc_level2_B)
        out_enc_level3_A, out_enc_level3_B = self.encoder_level3(inp_enc_level3_A, inp_enc_level3_B)
        self.loss += self.encoder_level3.loss

        inp_enc_level4_A = self.down3_4_A(out_enc_level3_A)
        inp_enc_level4_B = self.down3_4_B(out_enc_level3_B)
        out_enc_level4_A, out_enc_level4_B = self.encoder_level4(inp_enc_level4_A, inp_enc_level4_B)
        self.loss += self.encoder_level4.loss

        out_enc_level4_A = self.CBAM_level4_A(out_enc_level4_A)
        out_enc_level3_A = self.CBAM_level3_A(out_enc_level3_A)
        out_enc_level2_A = self.CBAM_level2_A(out_enc_level2_A)

        out_enc_level4_B = self.CBAM_level4_B(out_enc_level4_B)
        out_enc_level3_B = self.CBAM_level3_B(out_enc_level3_B)
        out_enc_level2_B = self.CBAM_level2_B(out_enc_level2_B)

        self.loss /= self.sum_num_enc_blocks

        return [out_enc_level4_A, out_enc_level3_A, out_enc_level2_A, out_enc_level1_A], \
            [out_enc_level4_B, out_enc_level3_B, out_enc_level2_B, out_enc_level1_B]
