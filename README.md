## Brain Tumor Segmentation with U-Net

A controlled ablation study of loss functions and spatial context for multimodal brain tumor segmentation on BraTS 2020.

## Overview

Accurate segmentation of brain tumors from multimodal MRI requires models that can distinguish tumor subregions with substantially different sizes and appearances.

This project investigates two questions using three controlled U-Net experiments.

1. Does combining cross-entropy and Dice loss improve tumor segmentation?
2. Does incorporating neighboring MRI slices improve performance over conventional 2D segmentation?

The best-performing model achieved a **mean Dice score of 0.7590** on 56 held-out patients.

## Qualitative Results

![Ground truth and model predictions](results/figures/qualitative_comparison.png)

## Experimental Results

All three models were trained for 25 epochs using the same patient-level partitions and evaluated on reconstructed patient volumes.

| Experiment | Input | Loss | WT | TC | ET | Mean Dice |
|---|---|---|---:|---:|---:|---:|
| A | 2D | CE | 0.7295 | 0.4780 | 0.4416 | 0.5497 |
| **B** | **2D** | **CE + Dice** | **0.8219** | **0.7631** | **0.6921** | **0.7590** |
| C | 2.5D | CE + Dice | 0.7655 | 0.7076 | 0.6480 | 0.7070 |

WT = Whole Tumor · TC = Tumor Core · ET = Enhancing Tumor
· CE = Cross-entropy

![Test Dice scores and confidence intervals](results/figures/evaluation_mean_ci.png)

## Key findings

- Adding Dice loss increased mean Dice by **20.93 percentage points**.
- The combined-loss 2D model improved performance on **54 of 56 patients**
  compared with the baseline.
- Adding adjacent slices reduced mean Dice by **5.20 percentage points**
  under the evaluated configuration.
- The combined-loss 2D model achieved the highest score across
  all three tumor regions and had the shortest training time.

## Dataset

The study uses 369 labeled patient volumes from the BraTS 2020 training dataset.

[Access the dataset on Kaggle](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation)

### MRI modalities

| Modality | Description |
|---|---|
| T1 | T1-weighted MRI |
| T1ce | Contrast-enhanced T1-weighted MRI |
| T2 | T2-weighted MRI |
| FLAIR | Fluid-attenuated inversion recovery |

### Patient-level splits

| Split | Patients | Percentage |
|---|---:|---:|
| Training | 258 | 69.9% |
| Validation | 55 | 14.9% |
| Testing | 56 | 15.2% |
| **Total** | **369** | **100%** |

The exact patient partitions are available in [splits/](splits/).

## Architecture

The experiments use a U-Net encoder-decoder architecture with
skip connections.

### 2D U-Net

A single axial slice from each of the four MRI modalities forms
a four-channel input.

```text
T1 ──────┐
T1ce ────┤
T2 ──────┼──► 240 × 240 × 4 ──► U-Net ──► Segmentation
FLAIR ───┘
```

### 2.5D U-Net

Three consecutive axial slices provide additional spatial context.

```text
Previous slice (4 channels) ──┐
Current slice  (4 channels) ──┼──► 12 channels ──► U-Net
Next slice     (4 channels) ──┘
                                      │
                                      ▼
                            Central slice prediction
```

## Training Configuration

| Configuration | Value |
|---|---|
| Image resolution | 240 × 240 |
| Base filters | 16 |
| Dropout | 0.2 |
| Learning rate | 0.001 |
| Batch size | 16 |
| Epochs per experiment | 25 |
| Training slices per patient per epoch | 48 |
| Random seed | 42 |
| Precision | Mixed float16 |
| Execution environment | Kaggle GPU |

### Validation performance

![Validation curves](results/figures/validation_curves.png)

### Computational cost

| Model | Parameters | Best epoch | Training time |
|---|---:|---:|---:|
| A | 1,941,300 | 23 | 151.0 min |
| B | 1,941,300 | 24 | 145.8 min |
| C | 1,942,452 | 24 | 226.5 min |

Training times include validation.

Total training and validation time was approximately
8 hours and 43 minutes.

## Additional Analysis

Patient-level Dice distributions

![Patient distributions](results/figures/patient_distributions.png)

Enhancing tumor size and segmentation performance

![Enhancing tumor analysis](results/figures/et_size_vs_dice.png)

Training losses

![Training losses](results/figures/training_losses.png)

Runtime comparison

![Runtime comparison](results/figures/runtime.png)

## Getting Started

### Clone the repository

```bash
git clone https://github.com/apoorv19151/Brain-Tumor-Segmentation.git
cd Brain-Tumor-Segmentation
```

### Reproduce on Kaggle

1. Import the [executed notebook](notebooks/brats2020_ablation.ipynb).
2. Attach the BraTS 2020 dataset.
3. Enable GPU acceleration.
4. Verify the dataset path.
5. Configure the experiment settings.
6. Execute the notebook from top to bottom.

The full training configuration uses the following settings.

```python
RUN_MODE = "full"
RUN_TRAINING = True
```

Review the execution settings before running the full study,
as training requires several hours of GPU time.

### Local environment

Python 3.11 is recommended.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Local execution requires updating Kaggle-specific paths and
configuring compatible hardware and dependencies.

The recorded experiment environment is available in
[env.json](results/env.json).

## Repository Structure

```text
Brain-Tumor-Segmentation/
├── notebooks/          # Executed experiment notebook
├── splits/             # Patient-level partitions
├── results/            # Metrics and experiment artifacts
│   ├── A_ce_2d/
│   ├── B_ce_dice_2d/
│   ├── C_ce_dice_25d/
│   └── figures/
├── requirements.txt
├── README.md
└── LICENSE
```

## References

- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [BraTS 2020 Challenge](https://www.med.upenn.edu/cbica/brats2020/)
- [BraTS 2020 Dataset on Kaggle](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation)
- [Original Kaggle implementation reference](https://www.kaggle.com/code/zeeshanlatif/brain-tumor-segmentation-using-u-net)

## License

The source code is distributed under the [MIT License](LICENSE).
The dataset remains subject to its respective terms of use.

This project is intended for research and educational purposes only.
