import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

class DINOHead(nn.Module):
    """DINO의 핵심! 벡터의 방향성(L2 Norm)만 남기는 특수 머리통!"""
    def __init__(self, cfg):
        super().__init__()
        # 3단 MLP (비선형성 추가)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.in_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.bottleneck_dim),
        )
        # 마지막 출력층 (여기가 치팅을 막는 핵심 병목 구간!)
        self.last_layer = nn.utils.weight_norm(nn.Linear(cfg.bottleneck_dim, cfg.out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1)

    def forward(self, x):
        x = self.mlp(x)
        # [핵심] 벡터의 길이(크기)를 무시하고 방향만 남긴다! (L2 Normalization)
        x = F.normalize(x, dim=-1, p=2)
        x = self.last_layer(x)
        return x

class MultiCropWrapper(nn.Module):
    """몸통(ViT)과 머리(DINOHead)를 조립하는 공장"""
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        # 여러 장의 크롭 이미지(Global + Local)가 들어오면 한 번에 ViT 통과!
        x = self.backbone(x)
        return self.head(x)