# Copyright (c) OpenMMLab. All rights reserved.
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mmengine.model import BaseModule

from mmselfsup.registry import MODELS


@MODELS.register_module()
class HOGGenerator(BaseModule):
    """Generate HOG feature for images.

    This module is used in MaskFeat to generate HOG feature. The code is
    modified from file `slowfast/models/operators.py
    <https://github.com/facebookresearch/SlowFast/blob/main/slowfast/models/operators.py>`_.
    Here is the link of `HOG wikipedia
    <https://en.wikipedia.org/wiki/Histogram_of_oriented_gradients>`_.

    Args:
        nbins (int): Number of bin. Defaults to 9.
        pool (float): Number of cell. Defaults to 8.
        gaussian_window (int): Size of gaussian kernel. Defaults to 16.
    """

    def __init__(self,
                 nbins: int = 9,
                 pool: int = 8,
                 gaussian_window: int = 16) -> None:
        super().__init__()
        self.nbins = nbins
        self.pool = pool
        self.pi = math.pi
        weight_x = torch.FloatTensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]])
        weight_x = weight_x.view(1, 1, 3, 3).repeat(3, 1, 1, 1).contiguous()
        weight_y = weight_x.transpose(2, 3).contiguous()
        self.register_buffer('weight_x', weight_x)
        self.register_buffer('weight_y', weight_y)

        self.gaussian_window = gaussian_window
        if gaussian_window:
            gaussian_kernel = self.get_gaussian_kernel(gaussian_window,
                                                       gaussian_window // 2)
            self.register_buffer('gaussian_kernel', gaussian_kernel)

    def get_gaussian_kernel(self, kernlen: int, std: int) -> torch.Tensor:
        """Returns a 2D Gaussian kernel array."""

        def _gaussian_fn(kernlen: int, std: int) -> torch.Tensor:
            n = torch.arange(0, kernlen).float()
            n -= n.mean()
            n /= std
            w = torch.exp(-0.5 * n**2)
            return w

        kernel_1d = _gaussian_fn(kernlen, std)
        kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
        return kernel_2d / kernel_2d.sum()

    def _reshape(self, hog_feat: torch.Tensor) -> torch.Tensor:
        """Reshape HOG Features for output."""
        hog_feat = hog_feat.flatten(1, 2)
        self.unfold_size = hog_feat.shape[-1] // 14
        hog_feat = hog_feat.permute(0, 2, 3, 1)
        hog_feat = hog_feat.unfold(1, self.unfold_size,
                                   self.unfold_size).unfold(
                                       2, self.unfold_size, self.unfold_size)
        hog_feat = hog_feat.flatten(1, 2).flatten(2)
        return hog_feat

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate hog feature for each batch images.

        Args:
            x (torch.Tensor): Input images of shape (N, 3, H, W).

        Returns:
            torch.Tensor: Hog features.
        """
        # input is RGB image with shape [B 3 H W]
        self.h, self.w = x.size(-2), x.size(-1)
        x = F.pad(x, pad=(1, 1, 1, 1), mode='reflect')
        gx_rgb = F.conv2d(
            x, self.weight_x, bias=None, stride=1, padding=0, groups=3)
        gy_rgb = F.conv2d(
            x, self.weight_y, bias=None, stride=1, padding=0, groups=3)
        norm_rgb = torch.stack([gx_rgb, gy_rgb], dim=-1).norm(dim=-1)
        phase = torch.atan2(gx_rgb, gy_rgb)
        phase = phase / self.pi * self.nbins  # [-9, 9]

        b, c, h, w = norm_rgb.shape
        out = torch.zeros((b, c, self.nbins, h, w),
                          dtype=torch.float,
                          device=x.device)
        phase = phase.view(b, c, 1, h, w)
        norm_rgb = norm_rgb.view(b, c, 1, h, w)
        if self.gaussian_window:
            if h != self.gaussian_window:
                assert h % self.gaussian_window == 0, 'h {} gw {}'.format(
                    h, self.gaussian_window)
                repeat_rate = h // self.gaussian_window
                temp_gaussian_kernel = self.gaussian_kernel.repeat(
                    [repeat_rate, repeat_rate])
            else:
                temp_gaussian_kernel = self.gaussian_kernel
            norm_rgb *= temp_gaussian_kernel

        out.scatter_add_(2, phase.floor().long() % self.nbins, norm_rgb)

        out = out.unfold(3, self.pool, self.pool)
        out = out.unfold(4, self.pool, self.pool)
        out = out.sum(dim=[-1, -2])

        self.out = F.normalize(out, p=2, dim=2)

        return self._reshape(self.out)

    def generate_hog_image(self, hog_out: torch.Tensor) -> np.ndarray:
        """Generate HOG image according to HOG features.

        Args:
            hog_out (torch.Tensor): HOG features with shape
                (1, C, nbins, H, W) as returned by :meth:`forward`.

        Returns:
            np.ndarray: Rendered HOG image of shape (H, W).
        """
        assert hog_out.size(0) == 1 and hog_out.size(1) == 3, \
            'Check the input batch size and the channel number, only support'\
            '"batch_size = 1".'
        return generate_hog_image(hog_out, cell_size=self.pool)


def generate_hog_image(hog_grid: torch.Tensor,
                       image: np.ndarray = None,
                       cell_size: int = 16) -> np.ndarray:
    """Render a HOG visualisation from a grid of HOG features.

    The function can either draw the orientation lines onto a blank canvas or
    overlay them on top of a provided image.

    Args:
        hog_grid (torch.Tensor): HOG feature tensor of
            shape (Channels, nbins, h, w).
            The channels are averaged before rendering.
        image (np.ndarray, optional): image of shape (H, W, C) or (H, W)
            to overlay the HOG lines on.  When provided, cell_size is
            inferred from the image dimensions and the HOG grid size.
            Defaults to None.
        cell_size (int): Side length (in pixels) of each HOG cell used when
            no overlay image is supplied.  Defaults to 16.

    Returns:
        np.ndarray: Rendered HOG image.

        * Shape (H, W, C) (uint8) when *image* is provided.
        * Shape (H, W) (uint8) when drawn on a blank canvas.
    """
    _, nbins, h_grid, w_grid = hog_grid.shape

    if image is not None:
        pool = image.shape[0] // h_grid
        if image.max() <= 1.0:
            hog_image = (image * 255).astype(np.uint8)
        else:
            hog_image = image.astype(np.uint8)
    else:
        pool = cell_size
        hog_image = np.zeros((h_grid * pool, w_grid * pool), dtype=np.uint8)

    # Average over the channel dimension and move to CPU.
    cell_gradient = hog_grid.mean(
        dim=0).detach().cpu().numpy()  # (nbins, h, w)
    cell_gradient = np.abs(cell_gradient)
    cell_gradient = np.nan_to_num(cell_gradient, nan=0.0)

    cell_half = pool // 2
    max_mag = cell_gradient.max()
    angle_gap = 180.0 / nbins  # HOG bins span [0°, 180°)

    for x in range(h_grid):
        for y in range(w_grid):
            cell_grad = cell_gradient[:, x, y] / (max_mag + 1e-8)
            for i, magnitude in enumerate(cell_grad):
                if magnitude < 0.01:
                    continue
                # +90° so lines are drawn along the edge directions
                angle_radian = math.radians(i * angle_gap + 90)
                cos_a = math.cos(angle_radian)
                sin_a = math.sin(angle_radian)
                cx = x * pool + cell_half
                cy = y * pool + cell_half
                x1 = cx + int(magnitude * cell_half * cos_a)
                y1 = cy + int(magnitude * cell_half * sin_a)
                x2 = cx - int(magnitude * cell_half * cos_a)
                y2 = cy - int(magnitude * cell_half * sin_a)
                intensity = int(255 * math.sqrt(magnitude))

                color = intensity if hog_image.ndim == 2 else (
                    intensity, ) * hog_image.shape[2]
                cv2.line(
                    hog_image, (y1, x1), (y2, x2), color=color, thickness=1)
    return hog_image
