import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ==============================================================================
class ResNetEncoder(nn.Module):
    def __init__(self, in_channels=1, feature_dim=512, freeze_layers=None):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        self.backbone = nn.ModuleDict({
            'conv1': nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            'bn1': resnet.bn1,
            'layer1': resnet.layer1,
            'layer2': resnet.layer2,
            'layer3': resnet.layer3,
            'layer4': resnet.layer4
        })

        with torch.no_grad():
            self.backbone['conv1'].weight.data.copy_(resnet.conv1.weight.data.mean(dim=1, keepdim=True))

        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.cbam = CBAM(64)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, feature_dim)

        self._freeze_specific_layers(freeze_layers)

    def _freeze_specific_layers(self, freeze_list):
        if freeze_list:
            for name in freeze_list:
                if name in self.backbone:
                    for param in self.backbone[name].parameters():
                        param.requires_grad = False

    def forward(self, x):
        x = self.backbone['conv1'](x)
        x = self.backbone['bn1'](x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.backbone['layer1'](x)
        x = self.backbone['layer2'](x)
        x = self.backbone['layer3'](x)
        x = self.backbone['layer4'](x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ==============================================================================
class MorphoFunctionalBlock(nn.Module):
    def __init__(self, feat_dim=512, num_heads=8, dropout=0.5, num_tokens=4):
        super().__init__()

        self.num_tokens = num_tokens
        self.token_dim = feat_dim // num_tokens

        # ✅ attention（现在是真正有效的）
        self.cross_attn_rest_to_cont = nn.MultiheadAttention(
            embed_dim=self.token_dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.cross_attn_cont_to_rest = nn.MultiheadAttention(
            embed_dim=self.token_dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(self.token_dim)
        self.norm2 = nn.LayerNorm(self.token_dim)

        # ✅ diff（关键）
        self.diff_proj = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # ✅ 融合（注意维度）
        self.fusion = nn.Sequential(
            nn.Linear(feat_dim * 3, feat_dim),  # r2c + c2r + diff
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def split_tokens(self, x):
        B, D = x.shape
        return x.view(B, self.num_tokens, self.token_dim)

    def merge_tokens(self, x):
        B, T, d = x.shape
        return x.reshape(B, T * d)

    def forward(self, feat_rest, feat_cont):

        # ===== 1️⃣ token化（关键！！！）=====
        rest_tokens = self.split_tokens(feat_rest)   # (B, T, d)
        cont_tokens = self.split_tokens(feat_cont)   # (B, T, d)

        # ===== 2️⃣ 双向 attention =====
        attn_r2c, _ = self.cross_attn_rest_to_cont(
            rest_tokens, cont_tokens, cont_tokens
        )

        attn_c2r, _ = self.cross_attn_cont_to_rest(
            cont_tokens, rest_tokens, rest_tokens
        )

        # ===== 3️⃣ residual + norm =====
        attn_r2c = self.norm1(attn_r2c + rest_tokens)
        attn_c2r = self.norm2(attn_c2r + cont_tokens)

        # ===== 4️⃣ 合并 token =====
        attn_r2c = self.merge_tokens(attn_r2c)  # (B, D)
        attn_c2r = self.merge_tokens(attn_c2r)  # (B, D)

        # ===== 5️⃣ diff（你的核心信号）=====
        diff = self.diff_proj(torch.abs(feat_cont - feat_rest))

        # ===== 6️⃣ 融合（强化 diff）=====
        combined = torch.cat([
            attn_r2c,
            attn_c2r,
            2 * diff   # ⭐ 强化差分（很关键）
        ], dim=1)

        out = self.fusion(combined)

        # ===== 7️⃣ 全局 residual（稳定 + 保信息）=====
        out = out + 0.5 * (feat_rest + feat_cont)

        return out, diff, attn_r2c

class ModalityAttentionFusion(nn.Module):
    def __init__(self, feat_dim=128, num_heads=8, dropout=0.5):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.norm = nn.LayerNorm(feat_dim)

        self.ffn = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, f_dia, f_rf, f_tn):
        """
        输入:
            f_dia, f_rf, f_tn: (B, D)
        """

        # ===== 1️⃣ 构建 token =====
        h = torch.stack([f_dia, f_rf, f_tn], dim=1)  # (B, 3, D)

        # ===== 2️⃣ 动态 query（关键！！！）=====
        query = h.mean(dim=1, keepdim=True)  # (B,1,D)

        # ===== 3️⃣ attention =====
        attn_out, attn_weights = self.attn(query, h, h)
        # attn_weights: (B, 1, 3)

        # ===== 4️⃣ residual =====
        out = self.norm(attn_out + query)

        # ===== 5️⃣ FFN =====
        out = out + self.ffn(out)

        out = out.squeeze(1)  # (B, D)

        # ===== 6️⃣ 提取权重（用于解释！！！）=====
        weights = attn_weights.squeeze(1)  # (B,3)

        return out, weights


# ==============================================================================
class TRIA_Net(nn.Module):
    def __init__(self, num_classes=2, clinical_dim=3, feat_dim=128,
                 freeze_layers=["layer1", "layer2", "layer4"]):
        super().__init__()

        # --- 核心修改：三支路独立 Backbone ---
        # 1. 膈肌专用分支 (处理 dia_rest, dia_cont)
        self.backbone_dia = ResNetEncoder(in_channels=1, feature_dim=feat_dim, freeze_layers=freeze_layers)

        # 2. 股直肌专用分支 (处理 rf_rest, rf_cont)
        self.backbone_rf = ResNetEncoder(in_channels=1, feature_dim=feat_dim, freeze_layers=freeze_layers)

        # 3. 舌肌专用分支 (处理 tongue)
        self.backbone_tn = ResNetEncoder(in_channels=1, feature_dim=feat_dim, freeze_layers=freeze_layers)

        # --- 交互模块与后续逻辑 ---
        self.interaction_dia = MorphoFunctionalBlock(feat_dim=feat_dim)
        self.interaction_rf = MorphoFunctionalBlock(feat_dim=feat_dim)

        self.fusion_attn = ModalityAttentionFusion(
            feat_dim=feat_dim,
            num_heads=4
        )

        self.film_generator = nn.Sequential(
            nn.Linear(clinical_dim, 64),
            nn.ReLU(),
            nn.Linear(64, feat_dim * 2)
        )

        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, imgs_dict, clinical):
        # A. 独立特征提取
        # 使用 backbone_dia 处理膈肌动静特征
        f_dia_r = self.backbone_dia(imgs_dict['dia_rest'])
        f_dia_c = self.backbone_dia(imgs_dict['dia_cont'])

        # 使用 backbone_rf 处理股直肌动静特征
        f_rf_r = self.backbone_rf(imgs_dict['rf_rest'])
        f_rf_c = self.backbone_rf(imgs_dict['rf_cont'])

        # 使用 backbone_tn 处理舌肌特征
        f_tn_origin = self.backbone_tn(imgs_dict['tongue'])

        # B. 模态内交互 (各自的分支特征进行动静融合)
        f_dia_fused, dia_diff, _ = self.interaction_dia(f_dia_r, f_dia_c)
        f_rf_fused, rf_diff, _ = self.interaction_rf(f_rf_r, f_rf_c)
        f_tn_fused = f_tn_origin  # 舌肌无动静对，保持原样

        bag_feat, weights = self.fusion_attn(
            f_dia_fused,
            f_rf_fused,
            f_tn_fused
        )

        w_dia = weights[:, 0:1]
        w_rf = weights[:, 1:2]
        w_tn = weights[:, 2:3]

        # D. FiLM 线性调制与分类
        film_params = self.film_generator(clinical)
        gamma, beta = torch.chunk(film_params, 2, dim=-1)
        fused_feat = (1 + gamma) * bag_feat + beta
        logits = self.classifier(fused_feat)

        return {
            "logits": logits,
            "gate_weights": {"dia": w_dia, "rf": w_rf, "tongue": w_tn},
            "features": {"fused_feat": fused_feat,
                         "f_dia": f_dia_fused,
                         "f_rf": f_rf_fused,
                         "f_tn": f_tn_fused,
                         "dia_diff": dia_diff,
                         "rf_diff": rf_diff,
                         }
        }