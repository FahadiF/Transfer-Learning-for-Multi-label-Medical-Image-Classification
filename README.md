# Transfer Learning for Multi-Label Retinal Disease Detection

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-ODIR-blue)
![License](https://img.shields.io/badge/License-MIT-green)

Multi-label retinal pathology classification (**Diabetic Retinopathy**, **Glaucoma**, and **Age-Related Macular Degeneration**) on the ODIR dataset using ImageNet-pretrained CNN backbones, attention mechanisms (Squeeze-and-Excitation & Multi-Head Attention), hybrid Focal + Class-Balanced loss, and model ensembling.

---

## Context & Team Attribution

- **Course:** Deep Learning (`521153S`), University of Oulu (**Team NeuroX**)
- **Authors:** **Fahad Ibne Fahian** & **Shane Dalumura Hettige** *(two-person project)*
- **My contribution:** Implemented and evaluated assigned backbone and attention models (`Fahad/`), contributed to experimental design, result analysis, report writing, and repository organisation; the final ensemble and report were produced collaboratively.

---

## Experimental Progression (Offsite Test Evaluation)

Training on **800** images with **200** validation images across imbalanced retinal pathology classes using Adam (`lr = 1e-4`, `20` epochs) and a hybrid **Focal + Class-Balanced loss** to counter healthy majority dominance:

| Approach | Offsite Macro-F1 | Notes |
| :--- | :---: | :--- |
| **Trained from scratch** | 61.3% | High variance and poor recall on minority pathologies |
| **ImageNet Transfer Learning** | 72.5% | Consistent lift from pretrained convolutional features |
| **Attention-Enhanced Backbone (SE / Multi-Head)** | 77.8% | Multi-head attention localized subtle retinal lesions better than SE |
| **ResNet18 + EfficientNet-B0 Voting Ensemble** | **80.7%** | Best generalization across classes (AMD **0.82**, DR **0.81**, Glaucoma **0.79** F1) |

---

## Repository Structure

```text
├── Fahad/                      # Individual backbone, attention & loss experiments
├── Shane/                      # Teammate backbone & training scripts
├── Report/                     # LaTeX source & compiled Team NeuroX technical report
├── pretrained_backbone/        # Cached ImageNet checkpoint weights
├── images/                     # ODIR training/validation/test fundus images
├── Final_Code.ipynb            # End-to-end training, validation & ensemble submission notebook
├── code_template.py            # Shared course evaluation skeleton
├── train.csv / val.csv         # Label splits
└── offsite_test.csv            # Held-out offsite test index
```

---

## Quick Start

```bash
git clone https://github.com/FahadiF/Transfer-Learning-for-Multi-label-Medical-Image-Classification.git
cd Transfer-Learning-for-Multi-label-Medical-Image-Classification
pip install torch torchvision pandas numpy scikit-learn jupyter
jupyter notebook Final_Code.ipynb
```

---

## Limitations

- **Limited sample size:** Experiments operate on an **800-image** training split and **200-image** validation split without external multi-hospital calibration.
- **Fixed training budget:** Models were evaluated under a fixed 20-epoch schedule (`lr = 1e-4`) suited to course compute constraints rather than exhaustive hyperparameter sweeps.

---

## License

MIT License — see [LICENSE](LICENSE).
