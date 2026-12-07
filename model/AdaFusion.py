import torch
import torch.nn as nn
from .Encoder import BaseEncoder, DualMoEEncoder, DualMoECrossEncoder
from .Decoder import BaseDecoder, MoEDecoder, MoECrossModulateDecoder, MoECrossFusionDecoder
from .MoEBlock import TUM

'''
1.双分支Encoder MoE(Version 1)
2.Decoder MoE()
3.添加仿射变换,其它方法有显式的退化引导,这里如果只是通过MoE隐式去提取还是有难度区分不同退化,
'''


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
        #                             ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)

        # self.encoder_B = BaseEncoder(inp_channels=inp_B_channels, dim=dim, num_blocks=num_blocks, heads=heads,
        #                             ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)

        '''
        3 1: 14500M
        4 1: 15700M
        4 2: 17200M
        5 1: 16300M
        5 2: 24000M /2
        '''
        self.encoder = DualMoEEncoder(inp_A_channels=inp_A_channels, inp_B_channels=inp_B_channels, dim=dim, num_blocks=num_blocks, heads=heads,
                                      ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type,
                                      num_experts=4,topk=1)

        # self.encoder = DualMoECrossEncoder(inp_A_channels=inp_A_channels, inp_B_channels=inp_B_channels, dim=dim, num_blocks=num_blocks, heads=heads,
        #                               ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)

        # self.decoder = BaseDecoder(out_channels=out_channels, dim=dim, num_blocks=num_blocks, heads=heads,
        #                            ffn_expansion_factor=ffn_expansion_factor, num_refinement_blocks=num_refinement_blocks,
        #                            bias=bias, LayerNorm_type=LayerNorm_type)

        # self.decoder = MoEDecoder(out_channels=out_channels, dim=dim, num_blocks=num_blocks, heads=heads,
        #                           ffn_expansion_factor=ffn_expansion_factor, num_refinement_blocks=num_refinement_blocks,
        #                           bias=bias, LayerNorm_type=LayerNorm_type)

        # self.decoder = MoECrossModulateDecoder(out_channels=out_channels, dim=dim, num_blocks=num_blocks, heads=heads,
        #                          ffn_expansion_factor=ffn_expansion_factor, num_refinement_blocks=num_refinement_blocks,
        #                          bias=bias, LayerNorm_type=LayerNorm_type)

        self.decoder = MoECrossFusionDecoder(out_channels=out_channels, dim=dim, num_blocks=num_blocks, heads=heads,
                                             ffn_expansion_factor=ffn_expansion_factor, num_refinement_blocks=num_refinement_blocks,
                                             bias=bias, LayerNorm_type=LayerNorm_type,
                                             num_experts=4,topk=1)

    def set_experiment_version(self, version):
        # Version 1: FreqSoft; Version 2: Grad8 (previous experiments).
        # Version 3 adds confident-routing loss; Version 4 adds spatial actions.
        tum_modules = [module for module in self.modules() if isinstance(module, TUM)]
        for module in tum_modules:
            module.set_experiment_version(version)
        self.experiment_version = version

    def forward(self, inp_img_A, inp_img_B):
        self.loss = inp_img_A.new_zeros(())
        # x_A = self.encoder_A(inp_img_A)
        # x_B = self.encoder_B(inp_img_B)
        x_A, x_B = self.encoder(inp_img_A, inp_img_B)

        out = self.decoder(x_A, x_B)

        # MoE损失,多卡训练需要返回该损失,不可在外部直接访问,因为多卡训练不复制属性
        self.loss = self.encoder.loss
        self.loss = self.decoder.loss

        self.loss = self.encoder.loss + self.decoder.loss

        return out, self.loss
