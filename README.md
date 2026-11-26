# 👁️ Explainable AI for Diabetic Retinopathy Grading

**with Uncertainty-Aware Referral and Resource-Constrained Prioritization**

[![Live Demo](https://img.shields.io/badge/🤗%20Live%20Demo-Try%20Now-blue)](https://huggingface.co/spaces/ashutosh-sharma-08/retinaguard-ai)
[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50+-red)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-orange)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A screening dashboard that grades diabetic retinopathy from a fundus photograph, reports **how reliable** each grade is, **shows the evidence**, recommends **referral** at a fixed sensitivity, and **ranks patients** when specialist time is limited.

**Major Project-I (CSEE-712P)** · Government Hydro Engineering College, Bandla, Bilaspur (H.P.) · CSE (AI & DS) · Session 2026–27

---

## 🚀 Live Demo

**[https://huggingface.co/spaces/ashutosh-sharma-08/retinaguard-ai](https://huggingface.co/spaces/ashutosh-sharma-08/retinaguard-ai)**

Runs entirely on CPU. No GPU required.

---

## 📊 Results

Evaluated once on a **locked test set of 539 images** from APTOS 2019, opened only after every threshold was frozen.

| Metric | Result |
|---|---|
| **Quadratic Weighted Kappa (QWK)** | **0.926** (95% CI 0.906–0.945) |
| Accuracy | 87.01% |
| Macro AUC | 96.46% |
| Error-detection AUROC | 0.863 |
| Accuracy on the 70% most certain cases | 96.0% |
| Referral sensitivity / specificity | 96.7% / 94.4% |
| Grad-CAM insertion − deletion | 0.273 (random maps: −0.005) |
| Lesion pointing game on IDRiD | 70.4% (chance: 29.7%) |
| Urgent cases in the top 30% of the queue | 97.1% |

---

## ✨ What the system does

The dashboard runs a six-step screening workflow:

1. **Patient details and image quality check** — retina crop, resize to 384 × 384
2. **AI grade** — 5-fold MaxViT-Tiny ensemble with per-fold votes
3. **Reliability** — uncertainty score and Low / Moderate / High risk level
4. **Explanation** — Grad-CAM heat map with ROI boxes over the regions used
5. **Referral and priority** — referral decision plus a capacity-aware queue rank
6. **Report** — a one-page PDF for the patient file

---

## 🧠 Method

**Data.** APTOS 2019 (3,662 images). A SHA-256 audit found 30 duplicate groups with conflicting grades; all 62 images were removed, leaving 3,600. A stratified **539-image test set was locked** and 3,061 images were split into 5 duplicate-grouped folds so that copies never cross folds. IDRiD was used as an external test set.

**Model selection.** **20 backbones** (ResNet, EfficientNet, MobileNet, ViT, Swin, MaxViT) were trained under **one identical recipe** — 384 × 384 input, ImageNet-1k pretraining, AdamW at 1e-4 with a cosine schedule, ≤20 epochs, dropout 0.3, and a loss of cross-entropy + 0.2 × SmoothL1 severity head. Selection used **five-fold cross-validated QWK only**. MaxViT-Tiny ranked first at 0.927.

**Decision layer.** 5 fold models × 20 Monte-Carlo dropout passes = 100 predictions per image, with per-fold temperature scaling. Uncertainty U = 1 − max probability. The referral threshold τ = 0.506 was chosen on out-of-fold data for ≥95% sensitivity and then **frozen before the test set was opened**. Priority score S = 0.7 × severity percentile + 0.3 × uncertainty percentile.

---

## 📁 Repository structure

```
├── dashboard.py              # the Streamlit app
├── app.py                    # launcher for Hugging Face Spaces
├── core/
│   ├── engine.py             # model loading, inference, Grad-CAM, decision layer
│   └── report.py             # PDF report generation
├── config/
│   └── decision_config.json  # frozen thresholds, temperatures, conformal settings
├── assets/                   # result figures shown in the app
├── weights/                  # model weights go here (not in this repo, see below)
├── samples/                  # demo images go here (not in this repo, see below)
└── requirements.txt
```

---

## 🛠️ Running it locally

### 1. Clone and install

```bash
git clone https://github.com/ashutoshsharma-08/DR-Screening-Dashboard.git
cd DR-Screening-Dashboard
pip install -r requirements.txt
```

### 2. Add the model weights

The five trained fold models are about 120 MB each, so they are **not stored in this repository** (GitHub's limit is 100 MB per file). Download them from the Hugging Face Space:

**[huggingface.co/spaces/ashutosh-sharma-08/retinaguard-ai/tree/main/weights](https://huggingface.co/spaces/ashutosh-sharma-08/retinaguard-ai/tree/main/weights)**

Place all five files in the `weights/` folder:

```
weights/
├── maxvit_tiny_tf_384.in1k_fold0_best.pth
├── maxvit_tiny_tf_384.in1k_fold1_best.pth
├── maxvit_tiny_tf_384.in1k_fold2_best.pth
├── maxvit_tiny_tf_384.in1k_fold3_best.pth
└── maxvit_tiny_tf_384.in1k_fold4_best.pth
```

### 3. Add demo images (optional)

Fundus images cannot be redistributed here. Download the [APTOS 2019 dataset](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) and copy any images into `samples/` to have them appear in the demo dropdown.

### 4. Run

```bash
streamlit run dashboard.py
```

Then open `http://localhost:8501`.

---

## ⚠️ Limitations

Stated openly, as in the project report:

- **QWK drops to 0.587 on IDRiD** without recalibration, because the camera differs. The model does detect the shift: mutual information rises from 0.046 to 0.109, so more images are flagged for human review.
- Only **26 severe NPDR images** in the test set, so that class's exact-grade accuracy (38.5%) is based on a very small sample. No severe or proliferative case was ever predicted as healthy, so none was missed for referral.
- **Not yet validated with ophthalmologists** in a prospective study.
- This is a **research prototype, not a certified medical device.** It must not be used for clinical diagnosis.

---

## 👥 Team

| Name | Roll No. |
|---|---|
| Ashutosh Sharma | 23010503014 |
| Priya | 23010503041 |
| Abhishek Kumar | 23010503003 |
| Pulkita Sharma | 23010503044 |

**Guide:** Dr. Ravi Kumar, Assistant Professor, CSE (AI & DS)

---

## 📄 Publication

The research paper has been **communicated to SANKALP 2027 (IEEE)**, Track 4, Paper ID 997.

---

## 📚 Key references

1. Z. Tu et al., "MaxViT: Multi-axis vision transformer," in *Proc. ECCV*, 2022, pp. 459–479.
2. V. Gulshan et al., "Development and validation of a deep learning algorithm for detection of diabetic retinopathy," *JAMA*, vol. 316, no. 22, 2016.
3. Y. Gal and Z. Ghahramani, "Dropout as a Bayesian approximation," in *Proc. ICML*, 2016.
4. R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. ICCV*, 2017.
5. M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. ICML*, 2019.

---

## 📝 License

Released under the [MIT License](LICENSE).

The APTOS 2019 and IDRiD datasets are the property of their respective owners and are subject to their own licence terms.
