
from torchvision.transforms import v2

NUM_CLASSES = 1.0
cutmix = v2.CutMix(num_classes=NUM_CLASSES)
mixup = v2.MixUp(num_classes=NUM_CLASSES)
cutmix_or_mixup = v2.RandomChoice([cutmix, mixup])
import torch
from torchvision.transforms import v2
import random
import numpy as np
import torch
import torch.nn as nn
import numpy as np
import torch


def cutmix(imgs_s, imgs_t, alpha=1.0):
    """
    Apply CutMix augmentation between two image batches.

    Args:
        imgs_s: Source batch of images (e.g., from source domain).
        imgs_t: Target batch of images (e.g., from target domain).
        alpha: Parameter for the Beta distribution.

    Returns:
        Mixed images.
    """
    # Shuffle the target images
    indices = torch.randperm(imgs_t.size(0))
    shuffled_imgs_t = imgs_t[indices]

    # Calculate lambda value for mixing
    lam = np.random.beta(alpha, alpha)

    # Get image dimensions
    image_h, image_w = imgs_s.shape[2:]
    cx = np.random.uniform(0, image_w)
    cy = np.random.uniform(0, image_h)
    w = image_w * np.sqrt(1 - lam)
    h = image_h * np.sqrt(1 - lam)

    # Define coordinates for the CutMix region
    x0 = int(np.round(max(cx - w / 2, 0)))
    x1 = int(np.round(min(cx + w / 2, image_w)))
    y0 = int(np.round(max(cy - h / 2, 0)))
    y1 = int(np.round(min(cy + h / 2, image_h)))

    # Apply CutMix: Mix the images by copying the region from target to source
    imgs_s[:, :, y0:y1, x0:x1] = shuffled_imgs_t[:, :, y0:y1, x0:x1]

    return imgs_s


class CutMixCollator:
    def __init__(self, alpha):
        self.alpha = alpha

    def __call__(self, batch):
        imgs_s, imgs_t = batch  # Expecting two batches: imgs_s (source) and imgs_t (target)
        mixed_imgs = cutmix(imgs_s, imgs_t, self.alpha)
        return mixed_imgs

