# RRDBNet architecture exported from original experiment
import torch
import torch.nn as nn
import torch.nn.functional as F


def initialize_weights(module, scale=1.0):
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, a=0.2, mode='fan_in', nonlinearity='leaky_relu')
        with torch.no_grad():
            module.weight.mul_(scale)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ResidualDenseBlock(nn.Module):

    def __init__(self, num_features=64, growth_channels=32, residual_scaling=0.2):
        super().__init__()
        nf = num_features
        gc = growth_channels
        self.residual_scaling = residual_scaling
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        for layer in [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5]:
            initialize_weights(layer, scale=0.1)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat([x, x1], dim=1)))
        x3 = self.lrelu(self.conv3(torch.cat([x, x1, x2], dim=1)))
        x4 = self.lrelu(self.conv4(torch.cat([x, x1, x2, x3], dim=1)))
        x5 = self.conv5(torch.cat([x, x1, x2, x3, x4], dim=1))
        return x + x5 * self.residual_scaling


class RRDB(nn.Module):

    def __init__(self, num_features=64, growth_channels=32, residual_scaling=0.2):
        super().__init__()
        self.residual_scaling = residual_scaling
        self.rdb1 = ResidualDenseBlock(num_features, growth_channels, residual_scaling)
        self.rdb2 = ResidualDenseBlock(num_features, growth_channels, residual_scaling)
        self.rdb3 = ResidualDenseBlock(num_features, growth_channels, residual_scaling)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return x + out * self.residual_scaling


class RRDBNet(nn.Module):

    def __init__(self, in_channels=3, out_channels=3, num_features=64, growth_channels=32, num_rrdb=8, residual_scaling=0.2, scale=4):
        super().__init__()
        if scale != 4:
            raise ValueError('Implementasi ini khusus upscale x4.')
        nf = num_features
        self.conv_first = nn.Conv2d(in_channels, nf, kernel_size=3, stride=1, padding=1)
        self.rrdb_trunk = nn.Sequential(*[RRDB(num_features=nf, growth_channels=growth_channels, residual_scaling=residual_scaling) for _ in range(num_rrdb)])
        self.trunk_conv = nn.Conv2d(nf, nf, 3, 1, 1)
        self.upconv1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.upconv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.hr_conv = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, out_channels, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        features = self.conv_first(x)
        trunk = self.rrdb_trunk(features)
        trunk = self.trunk_conv(trunk)
        features = features + trunk
        features = F.interpolate(features, scale_factor=2, mode='nearest')
        features = self.lrelu(self.upconv1(features))
        features = F.interpolate(features, scale_factor=2, mode='nearest')
        features = self.lrelu(self.upconv2(features))
        features = self.lrelu(self.hr_conv(features))
        output = self.conv_last(features)
        return output


