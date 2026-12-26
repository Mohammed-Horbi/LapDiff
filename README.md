# LapDiff: Donor-Free Multi-Source Frequency-Guided Fusion in Latent Diffusion for Utility-Preserving Face Anonymization

LapDiff is a donor-free, privacy-preserving face anonymization framework designed to suppress facial identity while preserving demographic attributes (age, gender, and race) and visual realism.

The framework combines **synthetic demographic prototypes, Laplacian frequency-guided latent diffusion, and semantic conditioning suppression (SCS)** to provide controllable privacy–utility–realism trade-offs.

## Overview

LapDiff consists of two main stages:

### 1. Offline Diffusion Model (Offline DM)

- Generates synthetic facial prototypes conditioned on demographic-class prompts.
- Constructs adaptive prototype banks for different demographic classes.
- Eliminates the need for real donor faces during online anonymization.

### 2. Online Diffusion Model (Online DM)

- Generates anonymized facial images using conditioned latent diffusion.
- Selects synthetic prototypes based on facial pose compatibility.
- Integrates synthetic-prototype and diffusion-prediction latents using multi-level Laplacian frequency fusion.
- Applies adaptive image–text conditioning and optional semantic conditioning suppression (SCS) to reduce identity leakage.


## Experimental Results

LapDiff was evaluated on the Multi-Task Faces (MTF) dataset using FaceNet and ConvNeXt.

The final LapDiff configuration with strong SCS achieved:

| Metric | Result |
|---|---:|
| FaceNet identity-recognition accuracy ↓ | 7.00% |
| ConvNeXt identity-recognition accuracy ↓ | 5.97% |
| FID ↓ | 43.59 |
| FaceNet gender accuracy ↑ | 93.85% |
| FaceNet age accuracy ↑ | 78.99% |
| FaceNet race accuracy ↑ | 98.08% |

These results demonstrate strong identity suppression while maintaining demographic utility, with trade-offs in realism relative to some alternative anonymization methods.

## Installation

**Requirements:** Python, PyTorch, and the dependencies specified in the repository.

Clone the repository (replace the placeholder with your actual repository URL):

```bash
git clone <REPOSITORY_URL>
cd LapDiff
```

Create a Conda environment:

```bash
conda create -n lapdiff python=3.12.8 -y
conda activate lapdiff
```
<!--
Install the project dependencies, **if a verified `requirements.txt` file is provided**:

```bash
pip install -r requirements.txt
```
-->

## Dataset Preparation

Obtain the [MTF dataset](https://drive.google.com/drive/folders/1uERP_FbNAqkMJ7Wy6cI6V8Op8QONsODP) through its authorized distribution source and organize the images and demographic annotations according to the repository's dataset-loading configuration.

The experiments use:

- 3,994 training images.
- 1,252 testing images.
- Demographic labels for age, gender, and race.
- Identity labels for evaluating identity recognizability.

The experimental protocol uses an image-disjoint, closed-set identity split: the training and test images are distinct, but identities may occur in both sets.

## Running LapDiff

The steps below describe the **execution workflow**. 

<!-- Exact Python entry points, command-line flags, configuration paths, and output directories must be filled in after verifying the released implementation. No executable script names are assumed here.-->

### Step 1 — Generate Synthetic Prototypes

Run the Offline DM to generate demographic-class-conditioned synthetic facial prototypes.

Each demographic class receives an adaptive number of prototypes according to its available testing samples. Save the generated prototypes in the configured synthetic prototype directory.

### Step 2 — Run Face Anonymization

Run the Online DM using the generated prototype bank. For the main LapDiff configuration:

- Diffusion steps: **500**.
- Pose-nearest prototype candidates: **K = 5**.
- Synthetic Laplacian weights (high, mid, low): **(0.75, 0.75, 0.45)**.
- Adaptive image-conditioning weights: **0.25**.
- Optional strong SCS: progressive **128 → 256 → 512** retained dimensions, using **prefix masking**.

Here is a sample of parameters:
```bash
Python LapDiff_inference.py
  --k_prototypes 25 `
  --use_level_weights `
  --pyramid_levels 3 `
  --fusion_frequency 5 `
  --latent_fusion `
  --no_target_fusion `
  --rotate_prototypes `
  --dynamic_prototype_rotation `
  --pose_aware_selection `
  --use_geometric_pose `
  --rotation_interval 50 `
  --stop_synthetic_at_step 300 `
  --image_weight 0.25 `
  --text_weight 0.75 `
  --high_freq_target 0.0 `
  --high_freq_synthetic 0.75 `
  --high_freq_prediction 0.25 `
  --low_freq_target 0.0 `
  --low_freq_synthetic 0.45 `
  --low_freq_prediction 0.55 `
  --scs_masking no_scs ` or one of these (strong, moderate, mild)
  --scs_mode full or one of these (prefix, suffix, random, middle)
```

### Step 3 — Evaluate Results

Evaluate the anonymized images using:

- **Privacy:** FaceNet and ConvNeXt identity recognition, plus ArcFace similarity.
- **Utility:** Gender, age, and race classification accuracy/F1.
- **Realism:** Fréchet Inception Distance (FID).

<!-- Use the same evaluation protocol and test split to reproduce the reported comparisons.-->

<!--
## Paper

**LapDiff: Donor-Free Multi-Source Frequency-Guided Fusion in Latent Diffusion for Utility-Preserving Face Anonymization**

Manuscript details and a formal citation will be added when publicly available.

## Citation

Citation information will be added upon publication.
-->

<!--
# LapDiff
Privacy protection and demographic utility preservation laplacian frequency based fusion.

# Model
The model used is the pretrained model of the Generative BlendPose framework.
https://github.com/Mohammed-Horbi/Generative-BlendPose-LDM
-->

