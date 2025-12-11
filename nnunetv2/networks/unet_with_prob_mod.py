from dynamic_network_architectures.architectures.unet import PlainConvUNet

import torch
from torch import nn


class ModConvUNet(nn.Module):
    def __init__(self, *args, **kwargs):
        self.plain_conv_unet = PlainConvUNet(*args, **kwargs)
        self.mod_logits = nn.Sequential(
            
        )