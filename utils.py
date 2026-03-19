"""
Utility functions for the LapDiff pipeline.

Provides helpers for loading / saving images, computing quality metrics,
and visualising Laplacian pyramid decompositions.
"""

import os
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_image(path: str, color: bool = True) -> np.ndarray:
    """Load an image from disk.

    Args:
        path: Absolute or relative path to the image file.
        color: If ``True`` (default) return a BGR image; otherwise return
            a single-channel grayscale image.

    Returns:
        Image as a uint8 NumPy array.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file cannot be decoded as an image.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    img = cv2.imread(path, flag)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img


def save_image(image: np.ndarray, path: str) -> None:
    """Save an image to disk.

    Args:
        image: uint8 NumPy array to save.
        path: Destination file path (directory must exist).
    """
    cv2.imwrite(path, image)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image (OpenCV convention) to RGB."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to BGR (OpenCV convention)."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------

def psnr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (PSNR) in dB.

    Args:
        original: Reference image (uint8).
        reconstructed: Reconstructed / protected image (uint8).

    Returns:
        PSNR value in decibels.  Returns ``float('inf')`` for identical images.
    """
    mse = np.mean((original.astype(np.float64) - reconstructed.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * np.log10(255.0 / np.sqrt(mse))


def ssim(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute Structural Similarity Index (SSIM).

    Args:
        original: Reference image (uint8, grayscale or BGR).
        reconstructed: Reconstructed / protected image (uint8).

    Returns:
        SSIM score in [-1, 1]; values closer to 1 indicate higher similarity.
    """
    img1 = original.astype(np.float64)
    img2 = reconstructed.astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(img1 ** 2, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 ** 2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean())


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def show_pyramid(
    pyramid: List[np.ndarray],
    title: str = "Laplacian Pyramid",
    cmap: Optional[str] = "gray",
    figsize: Optional[Tuple[int, int]] = None,
) -> plt.Figure:
    """Visualise a Laplacian (or Gaussian) pyramid as a figure.

    Args:
        pyramid: List of pyramid levels (NumPy arrays).
        title: Figure title.
        cmap: Colour map used for display.
        figsize: Optional ``(width, height)`` in inches.

    Returns:
        Matplotlib :class:`~matplotlib.figure.Figure` object.
    """
    n = len(pyramid)
    if figsize is None:
        figsize = (4 * n, 4)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    for ax, level in zip(axes, pyramid):
        band = level
        if band.ndim == 3:
            band = cv2.cvtColor(band, cv2.COLOR_BGR2RGB)
        # Normalise for display
        band_disp = band - band.min()
        denom = band_disp.max()
        if denom > 0:
            band_disp = band_disp / denom
        ax.imshow(band_disp, cmap=cmap)
        ax.axis("off")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    return fig


def show_comparison(
    images: List[np.ndarray],
    labels: Optional[List[str]] = None,
    title: str = "Comparison",
    figsize: Optional[Tuple[int, int]] = None,
) -> plt.Figure:
    """Display multiple images side-by-side for comparison.

    Args:
        images: List of uint8 images to display (grayscale or BGR).
        labels: Optional list of subplot labels (one per image).
        title: Figure title.
        figsize: Optional ``(width, height)`` in inches.

    Returns:
        Matplotlib :class:`~matplotlib.figure.Figure` object.
    """
    n = len(images)
    if figsize is None:
        figsize = (5 * n, 5)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    for idx, (ax, img) in enumerate(zip(axes, images)):
        disp = img
        if disp.ndim == 3:
            disp = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        ax.imshow(disp, cmap="gray" if disp.ndim == 2 else None)
        ax.axis("off")
        if labels is not None and idx < len(labels):
            ax.set_title(labels[idx], fontsize=12)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    return fig


def make_synthetic_face(size: int = 128) -> np.ndarray:
    """Generate a simple synthetic face-like image for testing purposes.

    Args:
        size: Side length of the square output image in pixels.

    Returns:
        uint8 grayscale image of shape ``(size, size)``.
    """
    img = np.ones((size, size), dtype=np.float32) * 200

    # Head
    cv2.ellipse(img, (size // 2, size // 2), (size // 3, size // 2 - 5), 0, 0, 360, 150, -1)

    # Eyes
    eye_y = size // 2 - size // 8
    eye_offset = size // 6
    cv2.circle(img, (size // 2 - eye_offset, eye_y), size // 18, 60, -1)
    cv2.circle(img, (size // 2 + eye_offset, eye_y), size // 18, 60, -1)

    # Nose
    nose_pts = np.array(
        [
            [size // 2, size // 2 - size // 16],
            [size // 2 - size // 18, size // 2 + size // 8],
            [size // 2 + size // 18, size // 2 + size // 8],
        ],
        dtype=np.int32,
    )
    cv2.polylines(img, [nose_pts], isClosed=True, color=100, thickness=1)

    # Mouth
    cv2.ellipse(
        img,
        (size // 2, size // 2 + size // 5),
        (size // 7, size // 14),
        0,
        0,
        180,
        80,
        2,
    )

    return np.clip(img, 0, 255).astype(np.uint8)
