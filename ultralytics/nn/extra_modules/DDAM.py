import torch
import torch.nn as nn
import torch.nn.functional as F

class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)
    def forward(self, x):
        return self.relu(x + 3) / 6

class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)

class DDAM(nn.Module):
    def __init__(self, inp, reduction=32):
        super(DDAM, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))   # 高度方向
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))   # 宽度方向

        mip = max(8, inp // reduction)

        # 横向分支
        self.conv_h1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn_h = nn.BatchNorm2d(mip)
        self.act_h = h_swish()
        self.conv_h2 = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)

        # 纵向分支
        self.conv_w1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn_w = nn.BatchNorm2d(mip)
        self.act_w = h_swish()
        self.conv_w2 = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()

        # 横向特征
        x_h = self.pool_h(x)  # [N,C,H,1]
        x_h = self.conv_h1(x_h)
        x_h = self.bn_h(x_h)
        x_h = self.act_h(x_h)
        a_h = self.conv_h2(x_h).sigmoid()

        # 纵向特征
        x_w = self.pool_w(x)  # [N,C,1,W]
        x_w = self.conv_w1(x_w)
        x_w = self.bn_w(x_w)
        x_w = self.act_w(x_w)
        a_w = self.conv_w2(x_w).sigmoid()

        # 扩展
        a_h = a_h.expand(-1, -1, -1, w)  # [N,C,H,1] → [N,C,H,W]
        a_w = a_w.expand(-1, -1, h, -1)  # [N,C,1,W] → [N,C,H,W]

        # 融合（继承实验一改动）
        # out = identity * (1 + a_w * a_h)
        out = identity * a_w * a_h   #V4

        return out