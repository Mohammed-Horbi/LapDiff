# LapDiff
Privacy protection and demographic utility preservation laplacian frequency based fusion.

## Overview

**LapDiff** decomposes face images using a **Laplacian pyramid** to separate:

- **High-frequency bands** — fine-grained identity features → protected via differential-privacy Laplace noise
- **Low-frequency bands** — coarse demographic cues (age, gender, skin tone) → preserved for utility

## Repository Structure

```
.
├── lapdiff.py      # Core LapDiff algorithm (Laplacian pyramid + DP noise + fusion)
├── utils.py        # I/O helpers, quality metrics (PSNR/SSIM), and visualisation
├── demo.ipynb      # End-to-end demonstration notebook
└── images/         # Sample inputs, decompositions, and pipeline diagram
```

## Quick Start

```python
from lapdiff import LapDiff
from utils import make_synthetic_face

face = make_synthetic_face(size=256)

ld = LapDiff(levels=4, epsilon=1.0, protect_levels=2)

# Privacy-protect a single image
protected = ld.protect(face)

# Decompose into demographic (low-freq) and identity (high-freq) components
low_freq, high_freq = ld.decompose(face)

# Fuse two images in the Laplacian domain
fused = ld.fuse(face_a, face_b)
```

## Dependencies

- `numpy`
- `opencv-python`
- `matplotlib`
- `scipy`

Install with:

```bash
pip install numpy opencv-python matplotlib scipy
```

## Pipeline

![LapDiff Pipeline](images/pipeline.png)

## Sample Results

| Original | Low-Frequency (Demographics) | High-Frequency (Identity) |
|----------|------------------------------|---------------------------|
| ![input](images/sample_input.png) | ![low](images/sample_low_freq.png) | ![high](images/sample_high_freq.png) |
