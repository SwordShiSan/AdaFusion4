import torch
import torch.nn as nn
from .MaskEncoder import DualMoEEncoder, SharedMoEEncoder
from .Decoder import BaseDecoder


class AdaFusion(nn.Module):
    def __init__(self, inp_A_channels=3, inp_B_channels=3, out_channels=3,
                 dim=48, num_blocks=[2, 2, 2, 2],
                 num_refinement_blocks=4,
                 heads=[1, 2, 4, 8],
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias'):
        super(AdaFusion, self).__init__()

        self.loss = None

        # self.encoder_A = BaseEncoder(inp_channels=inp_A_channels, dim=dim, num_blocks=num_blocks, heads=heads,
        #                              ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)

        # self.encoder_B = BaseEncoder(inp_channels=inp_B_channels, dim=dim, num_blocks=num_blocks, heads=heads,
        #                              ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)

        # self.encoder = DualMoEEncoder(inp_A_channels=inp_A_channels, inp_B_channels=inp_B_channels, dim=dim, num_blocks=num_blocks, heads=heads,
        #                               ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)

        self.encoder = SharedMoEEncoder(inp_A_channels=inp_A_channels, inp_B_channels=inp_B_channels, dim=dim, num_blocks=num_blocks, heads=heads,
                                      ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)

        self.decoder = BaseDecoder(out_channels=out_channels, dim=dim, num_blocks=num_blocks, heads=heads,
                                   ffn_expansion_factor=ffn_expansion_factor, num_refinement_blocks=num_refinement_blocks,
                                   bias=bias, LayerNorm_type=LayerNorm_type)

    def forward(self, inp_img_A, inp_img_B, mask_A, mask_B):
        self.loss = torch.tensor(0.0).cuda()
        # x_A = self.encoder_A(inp_img_A)
        # x_B = self.encoder_B(inp_img_B)
        x_A, x_B = self.encoder(inp_img_A, inp_img_B, mask_A, mask_B)

        out = self.decoder(x_A, x_B)

        # MoE损失,多卡训练需要返回该损失,不可在外部直接访问,因为多卡训练不复制属性
        self.loss = self.encoder.loss
        # self.loss = self.decoder.loss

        return out, self.loss
