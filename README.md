# FocusAudit: Quantitative Shortcut & Saliency Auditing for Lightweight Vision Models

**FocusAudit** is an end-to-end model auditing and debiasing framework designed to detect, quantify, and mitigate **spurious correlations (background shortcuts)** in lightweight Computer Vision models.

---

## 1. Problem Statement
Currently, ML engineers deploying lightweight vision models in real-world environments struggle with **silent accuracy collapses caused by background shortcuts (Clever Hans effect)** that standard average accuracy fails to detect. 

**FocusAudit** addresses this by combining:
1. **Subgroup Slice Evaluation:** Measuring *Worst-Group Accuracy* alongside standard average accuracy.
2. **Quantitative Explainability (FBAR):** Moving beyond qualitative heatmaps by computing the **Foreground-to-Background Attribution Ratio (FBAR)** using Grad-CAM++ and ground-truth segmentation masks.
3. **Group-Balanced Debiasing:** Retraining lightweight architectures (`MobileNetV3-Small`) with subgroup loss reweighting to shift model attention from spurious backgrounds back to the true object.
4. **Interactive Counterfactual Stress-Testing:** A Streamlit dashboard allowing users to inspect saliency maps and apply live background masking to test model reliance on context.

---

## 2. Dataset & Spurious Bias Structure
We evaluate our framework on the **Waterbirds Benchmark Dataset** (Sagawa et al.), where foreground bird species (*Waterbird* vs. *Landbird*) are strongly correlated (95%) with background environments (*Water* vs. *Land*) in the training split, while the test split is balanced across all four subgroups:

| Subgroup | Bird Class | Background | Train Split | Test Split |
| :--- | :--- | :--- | :---: | :---: |
| **Group 1 (Majority)** | Landbird | Land | 3,498 (73.0%) | 2,255 |
| **Group 2 (Minority - Trap)** | Landbird | Water | 184 (3.8%) | 2,255 |
| **Group 3 (Minority - Trap)** | Waterbird | Land | 56 (1.2%) | 642 |
| **Group 4 (Majority)** | Waterbird | Water | 1,057 (22.0%) | 642 |

---

## 3. Methodology & Architecture
1. **Data Pipeline & EDA:** Automated verification of subgroup imbalance and pixel-level segmentation masks.
2. **Baseline Model (ERM):** `MobileNetV3-Small` trained using standard Empirical Risk Minimization (cross-entropy loss without subgroup awareness).
3. **Debiased Model (Group-Balanced Reweighting):** `MobileNetV3-Small` trained with inverse subgroup-frequency sample weights to penalize errors on rare background combinations.
4. **Quantitative Saliency Metric (FBAR):**
   $$\text{FBAR} = \frac{\sum_{(i,j) \in \text{Mask}_{\text{bird}}} \text{GradCAM++}(i,j)}{\sum_{(i,j) \in \text{Image}} \text{GradCAM++}(i,j)}$$
   Measures the exact fraction of model attribution energy falling inside the true foreground object.

---

## 4. Experimental Results *(To be updated after training)*

| Model (`MobileNetV3-Small`) | Avg Test Acc (%) | Worst-Group Acc (%) | Mean FBAR (Object Focus %) |
| :--- | :---: | :---: | :---: |
| **Baseline (Standard ERM)** | `[TBD]` | `[TBD]` | `[TBD]` |
| **FocusAudit (Debiased)** | `[TBD]` | `[TBD]` | `[TBD]` |

---

## 5. Project Structure
```text
FocusAudit/
├── notebooks/
│   └── 01_eda_and_training.ipynb   # Dataset EDA, ERM vs Debiased training & FBAR audit
├── models/
│   ├── baseline_mobilenet.pth      # Standard ERM model weights
│   └── debiased_mobilenet.pth      # Group-balanced debiased model weights
├── sample_images/                  # Curated test images & ground-truth masks for live demo
├── app.py                          # Interactive Streamlit Stress-Testing Dashboard
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation