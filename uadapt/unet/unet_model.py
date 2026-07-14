
""" Full assembly of the parts to form the complete network """

# https://github.com/milesial/Pytorch-UNet/tree/master
# https://github.com/lucidrains/denoising-diffusion-pytorch/tree/main

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
from torch import nn
from functools import partial
from unet_parts import *
from AdaIN_A import * 


""" Full assembly of the parts to form the complete network """

adin_layer = AdaIN()
adin = AdaINx()
wct = WCT()
wctad = WCTAD()

import torch
import torch.nn as nn
import torch
import torch.nn as nn

class UNet(nn.Module):
    def __init__(self, 
                 n_channels, 
                 bilinear=False,
                 t_emb_size: int = 128,
                 max_time_steps: int = 1000):
        
        super(UNet, self).__init__()

        self.n_channels = n_channels
        self.bilinear = bilinear

        # Positional embedding for time steps
        self.t_embedding = nn.Sequential(
            PositionalEncoding(max_time_steps, t_emb_size),
            nn.Linear(t_emb_size, t_emb_size)
        )

        # U-Net architecture components (encoder)
        self.inc = DoubleConv(n_channels, 64)
        self.res_dn0 = ResNetBlock(64, 64, activation=nn.GELU, t_size=t_emb_size)
        self.down1 = Down(64, 128)
        self.res_dn1 = ResNetBlock(128, 128, activation=nn.GELU, t_size=t_emb_size)
        self.down2 = Down(128, 256)
        self.res_dn2 = ResNetBlock(256, 256, activation=nn.GELU, t_size=t_emb_size)
        self.down3 = Down(256, 512)
        self.res_dn3 = ResNetBlock(512, 512, activation=nn.GELU, t_size=t_emb_size)

        self.adin = AdaIN()
        self.wct = WCT()
        self.wctad = WCTAD()

        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.res_dn4 = ResNetBlock(1024, 1024, activation=nn.GELU, t_size=t_emb_size)

        # U-Net architecture components (decoder)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.res_up1 = ResNetBlock(512, 512, activation=nn.GELU, t_size=t_emb_size)

        self.up2 = Up(512, 256 // factor, bilinear)
        self.res_up2 = ResNetBlock(256, 256, activation=nn.GELU, t_size=t_emb_size)

        self.up3 = Up(256, 128 // factor, bilinear)
        self.res_up3 = ResNetBlock(128, 128, activation=nn.GELU, t_size=t_emb_size)

        self.up4 = Up(128, 64, bilinear)
        self.res_up4 = ResNetBlock(64, 64, activation=nn.GELU, t_size=t_emb_size)

        self.conv_out = nn.Conv2d(64, 3, kernel_size=1)

    def t_embedding_layer(self, t):
        # Generate time embedding
        if t is not None:
            return self.t_embedding(t)
        return None

    def encoder(self, x, t_emb):
        x1 = self.inc(x)
        x1 = self.res_dn0(x1, t_emb)
        
        x2 = self.down1(x1)
        x2 = self.res_dn1(x2, t_emb)

        x3 = self.down2(x2)
        x3 = self.res_dn2(x3, t_emb)

        x4 = self.down3(x3)
        x4 = self.res_dn3(x4, t_emb)

        x5 = self.down4(x4)
        x5 = self.res_dn4(x5, t_emb)

        return x5, x4, x3, x2, x1

    def decoder(self, x5, x4, x3, x2, x1, t_emb):
        x = self.up1(x5, x4)
        x = self.res_up1(x, t_emb)

        x = self.up2(x, x3)
        x = self.res_up2(x, t_emb)

        x = self.up3(x, x2)
        x = self.res_up3(x, t_emb)
        
        x = self.up4(x, x1)
        x = self.res_up4(x, t_emb)
        
        x = self.conv_out(x)

        return x

    def forward(self, content_feat, style_feat, t_emb):
        # Ensure all inputs are on the same device as the model
        device = next(self.parameters()).device
        content_feat = content_feat.to(device)
        style_feat = style_feat.to(device)
        t_emb = t_emb

        # Generate time embeddings
        t_emb = self.t_embedding_layer(t_emb)

        # Save the original input image
        r = content_feat.clone()

        # Encode content and style features
        content_encoded = self.encoder(content_feat, t_emb)
        style_encoded = self.encoder(style_feat, t_emb)

        # Blend content and style using AdaIN
        stylized_feat = []
        for c_feat, s_feat in zip(content_encoded, style_encoded):
            stylized_feat.append(self.wct.transform(c_feat, s_feat))

        # Decode blended features to reconstruct the stylized image
        x5, x4, x3, x2, x1 = stylized_feat
        reconstructed_img = self.decoder(x5, x4, x3, x2, x1, t_emb)

        # Skip connection
        reconstructed_img = (reconstructed_img + r) / 2

        # Clamp output to valid range
        reconstructed_img = torch.clamp(reconstructed_img, 0, 1)

        return reconstructed_img






'''
# Create an instance of the UNet model
unet_model = UNet(
    n_channels=3,
    bilinear=False,
    t_emb_size=128,
    max_time_steps=1000
)
'''



