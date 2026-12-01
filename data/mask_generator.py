import math
import torch
import random
import numpy as np

'''
Version1:
互补mask修改,0为mask区域,1为可见区域---1.先固定mask比例,可见光0.3-0.7,红外反之0.7-0.3;2.设置共同可见区域;3.设置共同不可见区域

Version2:
考虑互补掩码对方模态填充,然后预训练共用一个Encoder(微调分别加载),设置0.1/0.2的共同不可见区域
'''


class MaskGenerator:
    def __init__(
            self,
            model_patch_size=1,
            mask_patch_sizes=(1, 4, 8, 16, 32),
            mask_patch_weights=(0, 0, 8, 0, 0),
            mask_type='binary',
            schedule_type='complementary',  # random or complementary or complementary_fill
            min_mask_ratio=0.3,
            max_mask_ratio=0.7,
            complementary_mask_ratio={"complementary_vi_visible_ratio": 0.4,
                                      "complementary_ir_visible_ratio": 0.4,
                                      "all_visible_ratio": 0.1,
                                      "all_novisible_ratio": 0.1},
            complementary_fill_mask_ratio={"fill_ratio": 0.4,
                                           "keep_ratio": 0.4,
                                           "all_novisible_ratio": 0.2},
    ):
        self.model_patch_size = model_patch_size
        self.mask_patch_sizes = mask_patch_sizes
        self.mask_patch_weights = mask_patch_weights
        self.mask_type = mask_type

        self.schedule_type = schedule_type
        self.max_mask_ratio = max_mask_ratio
        self.min_mask_ratio = min_mask_ratio
        self.complementary_mask_ratio = complementary_mask_ratio
        self.complementary_fill_mask_ratio = complementary_fill_mask_ratio

    def _get_mask_ratio(self):
        if self.schedule_type == 'random':
            return random.uniform(self.min_mask_ratio, self.max_mask_ratio)
        elif self.schedule_type == 'complementary':
            return self.complementary_mask_ratio
        elif self.schedule_type == 'complementary_fill':
            return self.complementary_fill_mask_ratio

    def mask(self, vi, ir, input_h, input_w):
        if self.schedule_type == 'random':
            return self.generate_random_mask(vi, ir, input_h, input_w)
        elif self.schedule_type == 'complementary':
            return self.generate_complementary_mask(vi, ir, input_h, input_w)
        elif self.schedule_type == 'complementary_fill':
            return self.generate_fill_complementary_mask(vi, ir, input_h, input_w)

    def _mask_random_image(self, x, input_h, input_w, rand_h, rand_w, scale, token_count, mask_ratio):
        # === mask逻辑 ===
        # 乱序,然后选mask_count个点坐标
        mask_count = int(np.ceil(token_count * mask_ratio))
        mask_idx = np.random.permutation(token_count)[:mask_count]
        mask = np.ones(token_count, dtype=int)
        mask[mask_idx] = 0

        # 放缩到模型patch_size
        mask = mask.reshape((rand_h, rand_w))
        mask = mask.repeat(scale, axis=0).repeat(scale, axis=1)  # H W
        mask = torch.FloatTensor(mask)

        # 裁剪mask回原图尺寸
        mask = mask[:input_h, :input_w]

        # 对输入x进行mask处理
        if self.mask_type == "binary":
            mask_token = torch.zeros((3, input_h, input_w))
        else:
            mask = mask * torch.rand((input_h, input_w))
            mask_token = torch.rand((3, input_h, input_w))

        x = x * mask + (1 - mask) * mask_token
        return x, mask

    def generate_random_mask(self, vi, ir, input_h, input_w):
        # TODO: 递减/随机mask_ratio,mask_patch_size随机1 4 8 16 32, 掩码策略随机/互补
        # TODO: 红外可见光的mask_patch_size保持一致

        # === 1. 更新mask_ratio（渐进策略）===
        mask_ratio = self._get_mask_ratio()

        # === 2. 随机选择mask块大小（多尺度策略）===
        mask_patch_size = random.choices(self.mask_patch_sizes, weights=self.mask_patch_weights, k=1)[0]

        assert mask_patch_size % self.model_patch_size == 0, "mask块大小不能被整除"

        # === padding到整除尺寸,确保mask大小被input整除 ===
        h_pad = input_h + (mask_patch_size - input_h % mask_patch_size) % mask_patch_size
        w_pad = input_w + (mask_patch_size - input_w % mask_patch_size) % mask_patch_size

        rand_h = h_pad // mask_patch_size
        rand_w = w_pad // mask_patch_size
        scale = mask_patch_size // self.model_patch_size
        token_count = rand_h * rand_w

        # === 3. mask逻辑 ===
        # 保持vi,ir相同的mask patch size
        vi, vi_mim_mask = self._mask_random_image(vi, input_h, input_w, rand_h, rand_w, scale, token_count, mask_ratio)
        ir, ir_mim_mask = self._mask_random_image(ir, input_h, input_w, rand_h, rand_w, scale, token_count, mask_ratio)

        return vi, vi_mim_mask, ir, ir_mim_mask

    def _mask_complementary_image(self, vi, ir, input_h, input_w, rand_h, rand_w, scale, token_count):
        # 对vi和ir进行互补mask生成,
        # 获取互补mask参数
        complementary_mask_ratio = self._get_mask_ratio()
        r_vi = complementary_mask_ratio["complementary_vi_visible_ratio"]
        r_ir = complementary_mask_ratio["complementary_ir_visible_ratio"]
        r_all_vis = complementary_mask_ratio["all_visible_ratio"]
        r_all_novis = complementary_mask_ratio["all_novisible_ratio"]

        # token 级别划分
        n_all_vis = int(round(token_count * r_all_vis))
        n_all_novis = int(round(token_count * r_all_novis))
        n_vi_only = int(round(token_count * r_vi))
        n_ir_only = token_count - n_all_vis - n_all_novis - n_vi_only  # 保证总数一致

        # 划分随机采样
        perm = np.random.permutation(token_count)
        idx_all_vis = perm[:n_all_vis]
        idx_all_novis = perm[n_all_vis:n_all_vis + n_all_novis]
        idx_vi_only = perm[n_all_vis + n_all_novis:n_all_vis + n_all_novis + n_vi_only]
        idx_ir_only = perm[n_all_vis + n_all_novis + n_vi_only:]

        # 1 = visible, 0 = masked
        vis_token_mask = np.zeros(token_count, dtype=np.float32)
        ir_token_mask = np.zeros(token_count, dtype=np.float32)
        vis_token_mask[idx_all_vis] = 1
        ir_token_mask[idx_all_vis] = 1
        # all_novisible: both stay 0
        vis_token_mask[idx_vi_only] = 1  # vi visible, ir masked
        ir_token_mask[idx_ir_only] = 1  # ir visible, vi masked

        # 4) reshape to grid and upsample to pixel resolution
        vis_mask = vis_token_mask.reshape((rand_h, rand_w))
        ir_mask = ir_token_mask.reshape((rand_h, rand_w))

        vis_mask = vis_mask.repeat(scale, axis=0).repeat(scale, axis=1)  # H_pad x W_pad
        ir_mask = ir_mask.repeat(scale, axis=0).repeat(scale, axis=1)

        # 5) crop to original input size
        vis_mask = vis_mask[:input_h, :input_w]
        ir_mask = ir_mask[:input_h, :input_w]

        # convert to torch.FloatTensor
        vis_mask = torch.FloatTensor(vis_mask)
        ir_mask = torch.FloatTensor(ir_mask)

        # 6) create mask tokens and apply (consistent with _mask_image)
        if self.mask_type == "binary":
            vis_mask_token = torch.zeros((3, input_h, input_w))
            ir_mask_token = torch.zeros((3, input_h, input_w))
        else:
            # if non-binary, introduce randomness per-pixel as in your _mask_image style
            vis_mask = vis_mask * torch.rand((input_h, input_w))
            ir_mask = ir_mask * torch.rand((input_h, input_w))
            vis_mask_token = torch.rand((3, input_h, input_w))
            ir_mask_token = torch.rand((3, input_h, input_w))

        # 7) apply masks to images (assume vi and ir are tensors [3,H,W])
        vi = vi * vis_mask + (1 - vis_mask) * vis_mask_token
        ir = ir * ir_mask + (1 - ir_mask) * ir_mask_token

        return vi, vis_mask, ir, ir_mask

    def generate_complementary_mask(self, vi, ir, input_h, input_w):

        # === 2. 随机选择mask块大小（多尺度策略）===
        mask_patch_size = random.choices(self.mask_patch_sizes, weights=self.mask_patch_weights, k=1)[0]

        assert mask_patch_size % self.model_patch_size == 0, "mask块大小不能被整除"

        # === padding到整除尺寸,确保mask大小被input整除 ===
        h_pad = input_h + (mask_patch_size - input_h % mask_patch_size) % mask_patch_size
        w_pad = input_w + (mask_patch_size - input_w % mask_patch_size) % mask_patch_size

        rand_h = h_pad // mask_patch_size
        rand_w = w_pad // mask_patch_size
        scale = mask_patch_size // self.model_patch_size
        token_count = rand_h * rand_w

        # === 3. mask逻辑 ===
        # 保持vi,ir相同的mask patch size
        vi, vi_mim_mask, ir, ir_mim_mask = self._mask_complementary_image(vi, ir, input_h, input_w, rand_h, rand_w, scale, token_count)

        return vi, vi_mim_mask, ir, ir_mim_mask

    def _mask_fill_complementary_image(self, vi, ir, input_h, input_w, rand_h, rand_w, scale, token_count):
        ratio_dict = self._get_mask_ratio()
        # Expect keys
        r_fill = float(ratio_dict["fill_ratio"])
        r_keep = float(ratio_dict["keep_ratio"])
        r_mask = float(ratio_dict["all_novisible_ratio"])

        # token counts
        n_keep = int(round(token_count * r_keep))
        n_fill = int(round(token_count * r_fill))
        n_mask = token_count - n_keep - n_fill  # ensure sum == token_count

        # random partition of token indices
        perm = np.random.permutation(token_count)
        idx_keep = perm[:n_keep]
        idx_fill = perm[n_keep:n_keep + n_fill]
        idx_mask = perm[n_keep + n_fill:]

        # token types: 0=keep, 1=swap(fill), 2=both_mask
        token_type = np.full(token_count, 2, dtype=np.int8)
        token_type[idx_keep] = 0
        token_type[idx_fill] = 1
        # idx_mask remain 2

        # token -> pixel grid, upsample by scale and crop
        token_grid = token_type.reshape((rand_h, rand_w))
        token_grid = np.repeat(np.repeat(token_grid, scale, axis=0), scale, axis=1)
        token_grid = token_grid[:input_h, :input_w]  # [H,W]

        # build boolean masks (CPU torch)
        grid_t = torch.from_numpy(token_grid)  # [H, W], dtype=int8
        mask_keep = (grid_t == 0)  # bool [H,W]
        mask_swap = (grid_t == 1)
        mask_both = (grid_t == 2)

        # expand to channel dim and float for arithmetic [1,H,W]
        mk = mask_keep.unsqueeze(0).float()
        mf = mask_swap.unsqueeze(0).float()
        mb = mask_both.unsqueeze(0).float()

        # mask token (binary -> zeros, else random)
        if self.mask_type == "binary":
            mask_token = torch.zeros_like(vi)  # [3,H,W]
        else:
            mask_token = torch.rand_like(vi)

        # apply: keep = both keep original; swap = exchange pixels; mask = mask_token
        vi_out = vi * mk + ir * mf + mask_token * mb
        ir_out = ir * mk + vi * mf + mask_token * mb

        # return mask that indicates both-not-visible region (1 = both masked)
        novisible_mask = ((token_grid != 2).astype(np.float32))  # 可见区域为1,都不可见区域mask为0
        novisible_mask = torch.from_numpy(novisible_mask) # [H,W]
        return vi_out, novisible_mask, ir_out, novisible_mask

    def generate_fill_complementary_mask(self, vi, ir, input_h, input_w):

        # === 2. 随机选择mask块大小（多尺度策略）===
        mask_patch_size = random.choices(self.mask_patch_sizes, weights=self.mask_patch_weights, k=1)[0]

        assert mask_patch_size % self.model_patch_size == 0, "mask块大小不能被整除"

        # === padding到整除尺寸,确保mask大小被input整除 ===
        h_pad = input_h + (mask_patch_size - input_h % mask_patch_size) % mask_patch_size
        w_pad = input_w + (mask_patch_size - input_w % mask_patch_size) % mask_patch_size

        rand_h = h_pad // mask_patch_size
        rand_w = w_pad // mask_patch_size
        scale = mask_patch_size // self.model_patch_size
        token_count = rand_h * rand_w

        # === 3. mask逻辑 ===
        # 保持vi,ir相同的mask patch size
        vi, vi_mim_mask, ir, ir_mim_mask = self._mask_fill_complementary_image(vi, ir, input_h, input_w, rand_h, rand_w, scale, token_count)

        return vi, vi_mim_mask, ir, ir_mim_mask


if __name__ == '__main__':
    import torch
    import cv2
    import numpy as np

    H, W = 96, 96

    # 构造全 1 的可见光 / 红外输入
    vi = torch.ones((3, H, W))
    ir = torch.ones((3, H, W)) * 0.5

    mask_gen = MaskGenerator(
        model_patch_size=1,
        mask_patch_sizes=(8,),
        mask_patch_weights=(1,),
        mask_type='binary',
        # schedule_type='complementary'
        schedule_type='complementary_fill'
    )

    # vi_m, vi_mask, ir_m, ir_mask = mask_gen.generate_complementary_mask(
    #     vi, ir, H, W
    # )

    vi_m, vi_mask, ir_m, ir_mask = mask_gen.mask(
        vi, ir, H, W
    )

    # =========================
    # 1. 保存 mask 后的图像
    # =========================
    vi_m_img = (vi_m.numpy() * 255).astype(np.uint8)  # [3,H,W]
    ir_m_img = (ir_m.numpy() * 255).astype(np.uint8)

    # 转成 HWC 方便 cv2 保存
    vi_m_img = np.transpose(vi_m_img, (1, 2, 0))
    ir_m_img = np.transpose(ir_m_img, (1, 2, 0))

    cv2.imwrite("./test_mask/vi_m.png", vi_m_img)
    cv2.imwrite("./test_mask/ir_m.png", ir_m_img)

    # =========================
    # 2. 保存 mask 本身
    # =========================
    vi_mask_img = (vi_mask.numpy() * 255).astype(np.uint8)  # [H,W]
    ir_mask_img = (ir_mask.numpy() * 255).astype(np.uint8)

    cv2.imwrite("./test_mask/vi_mask.png", vi_mask_img)
    cv2.imwrite("./test_mask/ir_mask.png", ir_mask_img)

    # =========================
    # 3. 共同区域可视化
    # =========================
    both_visible = ((vi_mask_img == 255) & (ir_mask_img == 255)).astype(np.uint8) * 255
    both_novisible = ((vi_mask_img == 0) & (ir_mask_img == 0)).astype(np.uint8) * 255

    cv2.imwrite("./test_mask/both_visible.png", both_visible)
    cv2.imwrite("./test_mask/both_novisible.png", both_novisible)

    # =========================
    # 4. 简单统计（可选）
    # =========================
    total = H * W
    print("vi visible ratio:", vi_mask_img.sum() / 255 / total)
    print("ir visible ratio:", ir_mask_img.sum() / 255 / total)
    print("both visible ratio:", both_visible.sum() / 255 / total)
    print("both novisible ratio:", both_novisible.sum() / 255 / total)

    print("Saved:")
    print("  vi_m.png, ir_m.png")
    print("  vi_mask.png, ir_mask.png")
    print("  both_visible.png, both_novisible.png")
