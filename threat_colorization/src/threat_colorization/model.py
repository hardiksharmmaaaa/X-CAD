"""A randomly initialized, two-input-channel U-Net for threat colorization."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        groups = min(8, outgoing)
        while outgoing % groups:
            groups -= 1
        self.layers = nn.Sequential(
            nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(groups, outgoing), nn.ReLU(),
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(groups, outgoing), nn.ReLU())

    def forward(self, x):
        return self.layers(x)


class RegionUNet(nn.Module):
    def __init__(self, base_channels=32):
        super().__init__()
        widths = [base_channels * 2 ** i for i in range(5)]
        self.down = nn.ModuleList(Block(2 if i == 0 else widths[i-1], w)
                                  for i, w in enumerate(widths))
        self.up = nn.ModuleList(Block(widths[i] + widths[i-1], widths[i-1])
                                for i in range(4, 0, -1))
        self.head = nn.Conv2d(widths[0], 2, 1)

    def forward(self, inputs):
        skips, value = [], inputs
        for i, block in enumerate(self.down):
            value = block(F.max_pool2d(value, 2) if i else value)
            skips.append(value)
        for block, skip in zip(self.up, reversed(skips[:-1])):
            value = F.interpolate(value, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            value = block(torch.cat((value, skip), dim=1))
        return self.head(value).tanh()


def region_l1(prediction, target, mask):
    """Equal weight per image; only foreground pixels contribute gradients."""
    counts = mask.sum((1, 2, 3))
    if torch.any(counts <= 0):
        raise ValueError('Every sample needs a nonempty threat mask.')
    per_image = ((prediction - target).abs() * mask).sum((1, 2, 3)) / (2 * counts)
    return per_image.mean()
