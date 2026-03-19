"""
LapDiff: Privacy Protection and Demographic Utility Preservation
via Laplacian Frequency-Based Fusion

This module implements the LapDiff algorithm, which uses Laplacian pyramid
decomposition to separate identity-related high-frequency features from
demographic utility-preserving low-frequency components of face images.
"""

import numpy as np
import cv2
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Laplacian Pyramid
# ---------------------------------------------------------------------------

def build_gaussian_pyramid(image: np.ndarray, levels: int) -> List[np.ndarray]:
    """Build a Gaussian pyramid from an image.

    Args:
        image: Input image as a NumPy array (H x W or H x W x C), float32.
        levels: Number of pyramid levels.

    Returns:
        List of images from finest (level 0) to coarsest (level ``levels``).
    """
    pyramid = [image.astype(np.float32)]
    for _ in range(levels):
        image = cv2.pyrDown(image.astype(np.float32))
        pyramid.append(image)
    return pyramid


def build_laplacian_pyramid(image: np.ndarray, levels: int) -> List[np.ndarray]:
    """Build a Laplacian pyramid from an image.

    Args:
        image: Input image as a NumPy array (H x W or H x W x C), float32.
        levels: Number of decomposition levels.

    Returns:
        List of Laplacian residuals (high-frequency detail maps) from finest
        to coarsest, plus the coarsest Gaussian as the last element.
    """
    gaussian_pyr = build_gaussian_pyramid(image, levels)
    laplacian_pyr: List[np.ndarray] = []
    for i in range(levels):
        size = (gaussian_pyr[i].shape[1], gaussian_pyr[i].shape[0])
        expanded = cv2.pyrUp(gaussian_pyr[i + 1], dstsize=size)
        laplacian = gaussian_pyr[i] - expanded
        laplacian_pyr.append(laplacian)
    laplacian_pyr.append(gaussian_pyr[levels])  # residual (low-freq base)
    return laplacian_pyr


def reconstruct_from_laplacian(laplacian_pyr: List[np.ndarray]) -> np.ndarray:
    """Reconstruct an image from its Laplacian pyramid.

    Args:
        laplacian_pyr: Laplacian pyramid as returned by
            :func:`build_laplacian_pyramid`.

    Returns:
        Reconstructed image as a float32 NumPy array.
    """
    image = laplacian_pyr[-1].astype(np.float32)
    for level in reversed(laplacian_pyr[:-1]):
        size = (level.shape[1], level.shape[0])
        image = cv2.pyrUp(image, dstsize=size) + level
    return image


# ---------------------------------------------------------------------------
# Differential-Privacy Noise
# ---------------------------------------------------------------------------

def add_laplace_noise(image: np.ndarray, sensitivity: float, epsilon: float) -> np.ndarray:
    """Add Laplace mechanism noise to an image for differential privacy.

    Args:
        image: Input array (any shape), float32.
        sensitivity: L1 sensitivity of the query / pixel values.
        epsilon: Privacy budget parameter (smaller ⟹ more noise / more private).

    Returns:
        Noisy image array of the same shape and dtype.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    scale = sensitivity / epsilon
    noise = np.random.laplace(0, scale, image.shape).astype(np.float32)
    return image + noise


# ---------------------------------------------------------------------------
# LapDiff Core
# ---------------------------------------------------------------------------

class LapDiff:
    """Laplacian frequency-based privacy-preserving image fusion.

    The algorithm decomposes each input image into a Laplacian pyramid,
    selectively applies differential-privacy noise to the high-frequency
    (identity-carrying) bands, and reconstructs a privacy-protected image
    that still preserves low-frequency demographic cues.

    Args:
        levels: Number of Laplacian pyramid decomposition levels.
        epsilon: Differential-privacy budget. Smaller values give stronger
            privacy but more visual distortion.
        sensitivity: Pixel-value L1 sensitivity used for the Laplace mechanism.
            Defaults to ``1.0`` for images normalised to ``[0, 1]``.
        protect_levels: Number of the *finest* (high-frequency) pyramid levels
            to protect.  Levels beyond this threshold are left intact to
            preserve demographic utility.
    """

    def __init__(
        self,
        levels: int = 4,
        epsilon: float = 1.0,
        sensitivity: float = 1.0,
        protect_levels: int = 2,
    ) -> None:
        if levels < 1:
            raise ValueError("levels must be >= 1")
        if protect_levels > levels:
            raise ValueError("protect_levels cannot exceed levels")
        self.levels = levels
        self.epsilon = epsilon
        self.sensitivity = sensitivity
        self.protect_levels = protect_levels

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def protect(self, image: np.ndarray) -> np.ndarray:
        """Apply privacy protection to a single image.

        Args:
            image: Input image, uint8 (0–255) or float32 (0–1), grayscale or
                BGR/RGB (H x W x C).

        Returns:
            Privacy-protected image clipped to [0, 255] as uint8.
        """
        img_f = self._to_float(image)
        pyr = build_laplacian_pyramid(img_f, self.levels)
        protected_pyr = self._apply_protection(pyr)
        reconstructed = reconstruct_from_laplacian(protected_pyr)
        return self._to_uint8(reconstructed)

    def fuse(self, image_a: np.ndarray, image_b: np.ndarray) -> np.ndarray:
        """Fuse two images in the Laplacian domain.

        High-frequency (identity) bands are taken from ``image_b`` with added
        privacy noise; low-frequency (demographic) bands are averaged from
        both inputs so that utility is maximised.

        Args:
            image_a: First input image (same constraints as :meth:`protect`).
            image_b: Second input image (must share spatial dimensions with
                ``image_a``).

        Returns:
            Fused image as uint8.
        """
        img_a = self._to_float(image_a)
        img_b = self._to_float(image_b)
        pyr_a = build_laplacian_pyramid(img_a, self.levels)
        pyr_b = build_laplacian_pyramid(img_b, self.levels)
        fused_pyr = self._fuse_pyramids(pyr_a, pyr_b)
        reconstructed = reconstruct_from_laplacian(fused_pyr)
        return self._to_uint8(reconstructed)

    def decompose(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Decompose an image into low-frequency and high-frequency parts.

        Args:
            image: Input image.

        Returns:
            Tuple of ``(low_freq, high_freq)`` reconstructed images as uint8.
            The low-frequency component captures demographic cues; the
            high-frequency component highlights fine identity details.
        """
        img_f = self._to_float(image)
        pyr = build_laplacian_pyramid(img_f, self.levels)

        # Low-frequency: keep only the coarse levels
        low_pyr = [np.zeros_like(b) for b in pyr[: self.protect_levels]]
        low_pyr += pyr[self.protect_levels :]
        low_img = self._to_uint8(reconstruct_from_laplacian(low_pyr))

        # High-frequency: keep only the fine levels
        high_pyr = pyr[: self.protect_levels]
        high_pyr += [np.zeros_like(b) for b in pyr[self.protect_levels :]]
        high_img = self._to_uint8(reconstruct_from_laplacian(high_pyr) + 0.5)

        return low_img, high_img

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_float(image: np.ndarray) -> np.ndarray:
        if image.dtype == np.uint8:
            return image.astype(np.float32) / 255.0
        return image.astype(np.float32)

    @staticmethod
    def _to_uint8(image: np.ndarray) -> np.ndarray:
        clipped = np.clip(image * 255.0, 0, 255)
        return clipped.astype(np.uint8)

    def _apply_protection(self, pyr: List[np.ndarray]) -> List[np.ndarray]:
        protected: List[np.ndarray] = []
        for i, band in enumerate(pyr):
            if i < self.protect_levels:
                noisy = add_laplace_noise(band, self.sensitivity, self.epsilon)
                protected.append(noisy)
            else:
                protected.append(band)
        return protected

    def _fuse_pyramids(
        self, pyr_a: List[np.ndarray], pyr_b: List[np.ndarray]
    ) -> List[np.ndarray]:
        fused: List[np.ndarray] = []
        for i, (band_a, band_b) in enumerate(zip(pyr_a, pyr_b)):
            if i < self.protect_levels:
                # Identity bands: use image_b with privacy noise
                noisy_b = add_laplace_noise(band_b, self.sensitivity, self.epsilon)
                fused.append(noisy_b)
            else:
                # Demographic bands: average both for maximum utility
                fused.append((band_a + band_b) / 2.0)
        return fused
