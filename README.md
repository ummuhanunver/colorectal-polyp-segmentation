# Colorectal Polyp Segmentation with U-Net

**Deep Learning-Based Medical Image Segmentation | PolypVision Studio**

This project focuses on colorectal polyp segmentation in gastrointestinal endoscopy images using deep learning. It compares Standard U-Net and Residual U-Net architectures with different loss functions.

The project also includes **PolypVision Studio**, an interactive Streamlit application for visualizing predictions, comparing models, exploring evaluation metrics, and analyzing segmentation errors.

> **Disclaimer:** This project is intended for academic and research purposes only. It is not designed or validated for clinical diagnosis.

---

## Project Objectives

- Develop deep learning models for colorectal polyp segmentation.
- Compare Standard U-Net and Residual U-Net architectures.
- Investigate BCE loss and combined BCE + Dice loss.
- Evaluate segmentation performance using Dice and Intersection over Union (IoU).
- Visualize predictions and investigate challenging segmentation cases.
- Provide an interactive interface for model inference and evaluation.

## Dataset

The project uses the **Kvasir-SEG** dataset.

- 1,000 endoscopic images
- 1,000 corresponding segmentation masks
- Image resolution: 256 × 256 pixels after preprocessing

Dataset source: https://datasets.simula.no/kvasir-seg/

### Dataset Split

| Subset | Number of Images | Percentage |
|---|---:|---:|
| Training | 700 | 70% |
| Validation | 150 | 15% |
| Testing | 150 | 15% |
| **Total** | **1,000** | **100%** |

Random seed: `42`

### Preprocessing

- Images resized to 256 × 256.
- Bilinear interpolation for images.
- Nearest-neighbor interpolation for masks.
- RGB images normalized to [0, 1].
- Masks converted to binary values.

No data augmentation was applied in the reported experiments.

## Models and Experiments

Four experimental configurations were implemented:

| Experiment | Architecture | Loss Function |
|---|---|---|
| 1 | Standard U-Net | BCE |
| 2 | Standard U-Net | BCE + Dice |
| 3 | Residual U-Net | BCE |
| 4 | Residual U-Net | BCE + Dice |

### Experimental Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 8 |
| Epochs | 10 |
| Input size | 256 × 256 |
| Evaluation metrics | Dice and IoU |
| Environment | Google Colab |

All models were trained from scratch.

## Experimental Results

The following table summarizes the reported test-set performance.

| Model | Loss | Test Dice | Test IoU |
|---|---|---:|---:|
| Standard U-Net | BCE | 0.4175 | 0.3133 |
| Standard U-Net | BCE + Dice | 0.5321 | 0.4188 |
| Residual U-Net | BCE | 0.6303 | 0.5185 |
| **Residual U-Net** | **BCE + Dice** | **0.6480** | **0.5308** |

**Best-performing configuration:** Residual U-Net + BCE + Dice.

The results indicate that the Residual U-Net combined with BCE and Dice loss achieved the highest Dice and IoU scores among the four experiments.

## PolypVision Studio

PolypVision Studio is an interactive web application developed with Streamlit.

It provides a visual environment for testing the trained models and examining their segmentation results.

### Application Features

**1. Studio**
- Upload an endoscopy image.
- Select one of the four trained models.
- Generate a predicted segmentation mask.
- View the original image, predicted mask, and overlay.
- Adjust prediction threshold and overlay intensity.
- Download prediction outputs.

**2. Compare**
- Run all four model configurations on the same image.
- Compare predicted masks and overlays.
- Calculate Dice and IoU when a matching reference mask is provided.
- Export comparison results as CSV.

**3. Analytics**
- View recorded test-set performance.
- Explore training and validation loss curves.
- Compare model metrics.
- Export evaluation and training history as CSV.

**4. Failure Analysis**
- Inspect challenging segmentation examples.
- Examine false-positive and false-negative regions.
- Review boundary disagreements.
- Calculate additional error metrics when a reference mask is provided.

**5. About**
- View project and dataset information.
- Review the research purpose and limitations.

## Running PolypVision Studio

### Requirements

- Python 3.10 or newer
- PyTorch
- Streamlit
- NumPy
- Pillow
- Pandas

### 1. Clone the Repository

```bash
git clone https://github.com/ummuhanunver/colorectal-polyp-segmentation.git
cd colorectal-polyp-segmentation
```

### 2. Create a Virtual Environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add Trained Model Weights

Create a folder named `weights` in the project root.

Place the four trained model checkpoints inside it:

```text
weights/
├── best_unet_bce.pth
├── best_unet_bce_dice.pth
├── best_resunet_bce.pth
└── best_resunet_bce_dice.pth
```

**Important:** Model checkpoint files are not included in the Git repository. They must be obtained separately from the project team.

### 5. Run the Application

```bash
python -m streamlit run app.py
```

Open the local address displayed in the terminal, usually:

`http://localhost:8501`

### 6. Run Tests

```bash
python -m unittest discover -s tests
```

## Project Structure

```text
colorectal-polyp-segmentation/
│
├── app.py
├── inference.py
├── models.py
├── evaluation.py
├── utils.py
├── requirements.txt
│
├── assets/
├── results/
├── tests/
├── views/
├── weights/                  # Model checkpoints shared separately
│
├── Colorectal_Polyp_Segmentation.ipynb
├── README.md
└── .gitignore
```

## Evaluation Notes and Limitations

- Analytics displays recorded notebook evaluation outputs and training logs. It does not perform a new evaluation of the entire test set.
- A discrepancy exists between the Standard U-Net + BCE direct evaluation output (Dice 0.3753, IoU 0.2737) and the final project summary (Dice 0.4175, IoU 0.3133). This requires confirmation by the project team.
- Studio metrics are calculated at the original uploaded image resolution, whereas notebook test metrics are calculated at 256 × 256.
- Failure Analysis uses a 5% reference-coverage threshold for exploratory small-polyp classification and a 3-pixel boundary band.
- The four worst-performing examples are taken from the original notebook evaluation.
- Small polyps, unclear boundaries, and irregular predictions remain challenging cases.
- Visual inspection is necessary when interpreting segmentation errors.

## Future Improvements

- Apply data augmentation to improve model generalization.
- Experiment with additional architectures and training configurations.
- Improve segmentation of small polyps and unclear boundaries.
- Expand the evaluation with additional test cases.
- Improve the interactive visualization and analysis tools.

## References

1. Ronneberger, O., Fischer, P., and Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.*
2. Jha, D. et al. (2020). *Kvasir-SEG: A Segmented Polyp Dataset.*
3. Kvasir-SEG Dataset: https://datasets.simula.no/kvasir-seg/

---

**PolypVision Studio | Colorectal Polyp Segmentation Research Project**

Academic project — Computer Engineering.