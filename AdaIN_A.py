import torch
import torch.nn as nn

import torch
import torch.nn as nn
import numpy as np
import cv2

# 
# https://github.com/sunshineatnoon/PytorchWCT/blob/master/util.py


class AdaIN(nn.Module):
    def __init__(self):
        super(AdaIN, self).__init__()
    
    def forward(self, content, style, style_strength=1.0, eps=1e-5, gamma=1.0):
        b, c, h, w = content.size()

        content_org = content.clone()
        
        # Generate Gaussian noise with controlled standard deviation
        noise = torch.randn_like(style) # * 0.4  # Scale down the noise
        
        # Apply noise to the style image
        style_with_noise = style * noise
        
        # Combine with the content image
        combined = content + style_with_noise
        
        # Calculate statistics for content
        content_std, content_mean = torch.std_mean(content.reshape(b, c, -1), dim=2, keepdim=True)
        
        # Calculate statistics for combined image
        combined_std, combined_mean = torch.std_mean(combined.reshape(b, c, -1), dim=2, keepdim=True)
        
        # Normalize the combined image
        normalized_combined = (combined.reshape(b, c, -1) - combined_mean) / (combined_std + eps)
        
        # Adapt mean and variance of the combined image to match the content image
        stylized_combined = normalized_combined * content_std + content_mean
        
        # Combine content and stylized image based on style strength
        output = (1 - style_strength) * content + style_strength * stylized_combined.reshape(b, c, h, w)
        
        # Clamp the output to ensure valid range [0, 1]
        output = torch.clamp(output, 0, 1)

        # Add or multiply the original image (r) to the final output
        output = (content_org + output)

        return output



import torch

class AdaINx:
    def __init__(self, eps=1e-5):
        self.eps = eps

    def calc_mean_std(self, feat):
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + self.eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std

    def adaptive_instance_normalization(self, content_feat, style_feat):
        assert (content_feat.size()[:2] == style_feat.size()[:2])
        size = content_feat.size()
        style_mean, style_std = self.calc_mean_std(style_feat)
        content_mean, content_std = self.calc_mean_std(content_feat)

        normalized_feat = (content_feat - content_mean.expand(size)) / content_std.expand(size)
        return normalized_feat * style_std.expand(size) + style_mean.expand(size)



import torch
import torch.nn as nn

class WCT(nn.Module):
    def __init__(self):
        super(WCT, self).__init__()

    def whiten_and_color(self, cF, sF):
        cF = cF.double()
        sF = sF.double()

        c_mean = torch.mean(cF, dim=1, keepdim=True)
        cF = cF - c_mean

        # Ensure torch.eye is on the same device as cF
        c_cov = torch.mm(cF, cF.t()).div(cF.size(1) - 1) + torch.eye(cF.size(0), device=cF.device).double()
        c_u, c_e, c_v = torch.svd(c_cov, some=False)

        k_c = cF.size(0)
        for i in range(cF.size(0)):
            if c_e[i] < 0.00001:
                k_c = i
                break

        s_mean = torch.mean(sF, dim=1, keepdim=True)
        sF = sF - s_mean

        # Ensure torch.eye is on the same device as sF
        s_cov = torch.mm(sF, sF.t()).div(sF.size(1) - 1) + torch.eye(sF.size(0), device=sF.device).double()
        s_u, s_e, s_v = torch.svd(s_cov, some=False)

        k_s = sF.size(0)
        for i in range(sF.size(0)):
            if s_e[i] < 0.00001:
                k_s = i
                break

        c_d = (c_e[:k_c]).pow(-0.5)
        whiten_cF = torch.mm(torch.mm(c_v[:, :k_c], torch.diag(c_d)), torch.mm(c_v[:, :k_c].t(), cF))

        s_d = (s_e[:k_s]).pow(0.5)
        targetFeature = torch.mm(torch.mm(torch.mm(s_v[:, :k_s], torch.diag(s_d)), s_v[:, :k_s].t()), whiten_cF)
        targetFeature = targetFeature + s_mean
        return targetFeature

    def transform(self, cF, sF, alpha=0.5):
        cF = cF.double()
        sF = sF.double()

        N, C, H, W = cF.size()
        cFView = cF.view(C, -1)
        sFView = sF.view(C, -1)

        targetFeature = self.whiten_and_color(cFView, sFView)
        targetFeature = targetFeature.view_as(cF)

        transformedFeature = alpha * targetFeature + (1 - alpha) * cF
        return transformedFeature.float()



import torch
import torch.nn as nn

class WCTAD(nn.Module):
    def __init__(self, eps=1e-5, device=None):
        super(WCTAD, self).__init__()
        self.eps = eps
        self.device = device or torch.device('cpu')  # Default to CPU if no device is specified

    def calc_mean_std(self, feat):
        # Calculate mean and standard deviation for AdaIN
        size = feat.size()
        assert len(size) == 4
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + self.eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std

    def adaptive_instance_normalization(self, content_feat, style_feat):
        # Perform AdaIN normalization
        assert content_feat.size()[:2] == style_feat.size()[:2]
        size = content_feat.size()
        # Our Modification Adding Noise (GAIN)
        noise = torch.randn_like(style_feat, device=self.device)  # Move noise to the correct device
        style_feat = (style_feat * (0.6 * noise)) + content_feat
        # Back to normal AdaIN
        style_mean, style_std = self.calc_mean_std(style_feat)
        content_mean, content_std = self.calc_mean_std(content_feat)

        normalized_feat = (content_feat - content_mean.expand(size)) / content_std.expand(size)
        return normalized_feat * style_std.expand(size) + style_mean.expand(size)

    def whiten_and_color(self, cF, sF):
        # Perform Whitening and Coloring Transformation (WCT)
        cF = cF.double()
        sF = sF.double()

        c_mean = torch.mean(cF, dim=1, keepdim=True)
        cF = cF - c_mean
        c_cov = torch.mm(cF, cF.t()).div(cF.size(1) - 1) + torch.eye(cF.size(0), device=self.device).double()
        c_u, c_e, c_v = torch.svd(c_cov, some=False)

        k_c = cF.size(0)
        for i in range(cF.size(0)):
            if c_e[i] < 0.00001:
                k_c = i
                break

        s_mean = torch.mean(sF, dim=1, keepdim=True)
        sF = sF - s_mean
        s_cov = torch.mm(sF, sF.t()).div(sF.size(1) - 1)
        s_u, s_e, s_v = torch.svd(s_cov, some=False)

        k_s = sF.size(0)
        for i in range(sF.size(0)):
            if s_e[i] < 0.00001:
                k_s = i
                break

        c_d = (c_e[:k_c]).pow(-0.5)
        whiten_cF = torch.mm(torch.mm(c_v[:, :k_c], torch.diag(c_d)), torch.mm(c_v[:, :k_c].t(), cF))

        s_d = (s_e[:k_s]).pow(0.5)
        targetFeature = torch.mm(torch.mm(torch.mm(s_v[:, :k_s], torch.diag(s_d)), s_v[:, :k_s].t()), whiten_cF)
        targetFeature = targetFeature + s_mean
        return targetFeature

    # Fusion strategy: Maximization
    def fuse_features_max(self, features1, features2):
        return torch.max(features1, features2)  # Element-wise maximum

    def transform(self, cF, sF, alpha=0.4):
        """
        Perform feature transformation using AdaIN or WCT.
        
        Args:
            cF (torch.Tensor): Content feature map of shape (N, C, H, W).
            sF (torch.Tensor): Style feature map of shape (N, C, H, W).
            alpha (float): Blend ratio for stylized output.
        
        Returns:
            torch.Tensor: Transformed feature map.
        """
        cF = cF.to(self.device)  # Ensure content features are on the correct device
        sF = sF.to(self.device)  # Ensure style features are on the correct device

        N, C, H, W = cF.size()

        targetFeature_1 = self.adaptive_instance_normalization(cF, sF)
        targetFeature_1 = targetFeature_1.view(C, -1)

        cF = cF.double()
        sF = sF.double()

        cFView = cF.view(C, -1)
        sFView = sF.view(C, -1)

        targetFeature_2 = self.whiten_and_color(cFView, sFView)

        targetFeature = self.fuse_features_max(targetFeature_2, targetFeature_1)

        targetFeature = targetFeature.view_as(cF)

        transformedFeature = alpha * targetFeature + (1 - alpha) * cF
        return transformedFeature.float()


