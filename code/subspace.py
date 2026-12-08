"""Memory-efficient channelwise DCT subspace operations for TSBA."""
from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn


class DCTSubspace:
    """Orthonormal low-frequency DCT basis, represented without a dense matrix.

    Inputs are channel-first arrays with shape (C, H, W). Directions are returned
    in the retained coefficient subspace and are orthogonal to the supplied source
    direction in pixel space.
    """

    def __init__(self, height: int, width: int, channels: int = 3,
                 low_h: int = 56, low_w: int = 56, orthogonal: bool = True) -> None:
        if min(height, width, channels, low_h, low_w) <= 0:
            raise ValueError("dimensions must be positive")
        if low_h > height or low_w > width:
            raise ValueError("retained DCT block exceeds image dimensions")
        self.height, self.width, self.channels = height, width, channels
        self.low_h, self.low_w = low_h, low_w
        # orthogonal=False is the "w/o Tangent" ablation: directions stay in the
        # subspace but keep their component along the source direction.
        self.orthogonal = orthogonal

    @classmethod
    def from_ratio(cls, height: int, width: int, channels: int = 3,
                   ratio: float = 0.25, orthogonal: bool = True) -> "DCTSubspace":
        """Keep the lowest `ratio` of frequencies along each side.

        Use this instead of a fixed block size so the subspace restricts the
        same share of the image at any resolution: ratio 0.25 gives 56x56 on
        224x224 ImageNet images (6.25% of coefficients) and 8x8 on 32x32 CIFAR.
        """
        if not 0 < ratio <= 1:
            raise ValueError("ratio must be in (0, 1]")
        low_h = max(1, int(round(height * ratio)))
        low_w = max(1, int(round(width * ratio)))
        return cls(height, width, channels=channels, low_h=low_h, low_w=low_w,
                   orthogonal=orthogonal)

    @property
    def dimension(self) -> int:
        return self.channels * self.low_h * self.low_w

    def coefficients(self, image: np.ndarray) -> np.ndarray:
        image = np.asarray(image, dtype=np.float64)
        self._check(image)
        return dctn(image, axes=(-2, -1), norm="ortho")

    def from_coefficients(self, coeff: np.ndarray) -> np.ndarray:
        coeff = np.asarray(coeff, dtype=np.float64).copy()
        self._check(coeff)
        coeff[:, self.low_h:, :] = 0.0
        coeff[:, :, self.low_w:] = 0.0
        return idctn(coeff, axes=(-2, -1), norm="ortho")

    def project(self, direction: np.ndarray) -> np.ndarray:
        coeff = self.coefficients(direction)
        coeff[:, self.low_h:, :] = 0.0
        coeff[:, :, self.low_w:] = 0.0
        return idctn(coeff, axes=(-2, -1), norm="ortho")

    def orthogonal_direction(self, coefficients: np.ndarray,
                             source_direction: np.ndarray,
                             *, eps: float = 1e-12) -> np.ndarray:
        """Project sampled retained coefficients onto U ∩ source_direction^⊥."""
        z = np.asarray(coefficients, dtype=np.float64).copy()
        if z.shape != (self.channels, self.low_h, self.low_w):
            raise ValueError("sample coefficients have the wrong shape")
        source = self.coefficients(source_direction)
        source = source[:, :self.low_h, :self.low_w]
        denominator = float(np.sum(source * source))
        if denominator > eps:
            z -= (float(np.sum(z * source)) / denominator) * source
        direction_coeff = np.zeros((self.channels, self.height, self.width), dtype=np.float64)
        direction_coeff[:, :self.low_h, :self.low_w] = z
        direction = idctn(direction_coeff, axes=(-2, -1), norm="ortho")
        norm = float(np.linalg.norm(direction.ravel()))
        if norm <= eps:
            raise ValueError("orthogonal projection produced a zero direction; resample coefficients")
        return direction / norm

    def sample_direction(self, rng: np.random.Generator,
                         source_direction: np.ndarray) -> np.ndarray:
        z = rng.standard_normal((self.channels, self.low_h, self.low_w))
        if not self.orthogonal:
            coeff = np.zeros((self.channels, self.height, self.width))
            coeff[:, :self.low_h, :self.low_w] = z
            direction = idctn(coeff, axes=(-2, -1), norm="ortho")
            return direction / np.linalg.norm(direction.ravel())
        return self.orthogonal_direction(z, source_direction)

    def _check(self, image: np.ndarray) -> None:
        if image.shape != (self.channels, self.height, self.width):
            raise ValueError(
                f"expected {(self.channels, self.height, self.width)}, got {image.shape}"
            )


class FullSpaceGaussian:
    """"w/o Subspace" ablation: full-image Gaussian directions.

    Same interface as DCTSubspace.sample_direction; directions stay orthogonal
    to the source direction (only the subspace restriction is removed).
    """

    def __init__(self, height: int, width: int, channels: int = 3,
                 orthogonal: bool = True) -> None:
        self.height, self.width, self.channels = height, width, channels
        self.low_h, self.low_w = height, width
        self.orthogonal = orthogonal

    @property
    def dimension(self) -> int:
        return self.channels * self.height * self.width

    def sample_direction(self, rng: np.random.Generator,
                         source_direction: np.ndarray) -> np.ndarray:
        z = rng.standard_normal((self.channels, self.height, self.width))
        if self.orthogonal:
            source = np.asarray(source_direction, dtype=np.float64)
            denominator = float(np.sum(source * source))
            if denominator > 1e-12:
                z -= (float(np.sum(z * source)) / denominator) * source
        return z / np.linalg.norm(z.ravel())
