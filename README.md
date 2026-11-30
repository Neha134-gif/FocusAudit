# FocusAudit: Quantitative Shortcut & Saliency Auditing for Lightweight Vision Models

**FocusAudit** is an end-to-end model auditing and debiasing framework designed to detect, quantify, and mitigate **spurious correlations (background shortcuts)** in lightweight Computer Vision models (`MobileNetV3-Small`).

---

## 1. Problem Statement
ML engineers deploying lightweight vision models in real-world environments often face **silent accuracy collapses caused by background shortcuts (Clever Hans effect)** that standard average accuracy fails to detect.

**FocusAudit** addresses this challenge through a 4-stage pipeline:
1. **Subgroup Slice Evaluation:** Auditing *Worst-Group Accuracy* across rare background combinations alongside standard average accuracy.
2. **Quantitative Explainability (FBAR):** Moving beyond qualitative heatmaps by computing the **Foreground-to-Background Attribution Ratio (FBAR)** using Grad-CAM++ and automated DeepLabV3 bird segmentation masks.
3. **Group-Balanced Debiasing:** Retraining `MobileNetV3-Small` with inverse subgroup-frequency sampling (`WeightedRandomSampler`) and background perturbations (`RandomResizedCrop`, `ColorJitter`) to break spurious background reliance.
4. **Interactive Counterfactual Stress-Testing:** A live Streamlit dashboard allowing users to inspect saliency maps and apply background interventions (Gaussian Blur / Neutral Gray) to verify true object focus.

---

## 2. Dataset & Spurious Bias Structure
Evaluated on the **Waterbirds Benchmark Dataset** (Sagawa et al. / WILDS), where foreground bird species (*Waterbird* vs. *Landbird*) have a 95% spurious correlation with background environments (*Water* vs. *Land*) in the training split, while the test split is balanced across all four subgroups:

| Subgroup | Bird Class | Background | Train Split | Test Split |
| :--- | :--- | :--- | :---: | :---: |
| **Group 0 (Majority)** | Landbird | Land | 3,498 (73.0%) | 2,255 |
| **Group 1 (Minority - Trap)** | Landbird | Water | 184 (3.8%) | 2,255 |
| **Group 2 (Minority - Trap)** | Waterbird | Land | 56 (1.2%) | 642 |
| **Group 3 (Majority)** | Waterbird | Water | 1,057 (22.0%) | 642 |

---

## 3. Experimental Results (`MobileNetV3-Small`)

| Metric | Baseline Model (Standard ERM) | FocusAudit Model (Debiased) | Impact |
| :--- | :---: | :---: | :---: |
| **Overall Average Test Accuracy** | 76.35% | 74.16% | -2.19% (Robustness trade-off) |
| **Worst-Group Accuracy (Waterbird on Land)** | **20.40%** | **43.61%** | **+23.21% (+2.14x jump)** |
| **Group 0: Landbird on Land** | 99.16% | 97.65% | -1.51% |
| **Group 1: Landbird on Water (Trap)** | 65.94% | 53.92% | -12.02% |
| **Group 2: Waterbird on Land (Trap)** | 20.40% | 43.61% | +23.21% |
| **Group 3: Waterbird on Water** | 88.79% | 93.30% | +4.51% |
| **Mean Object Focus (FBAR)** | **42.27%** | **50.14%** | **+7.87% more focus on bird** |
| **Trap-Group Object Focus (FBAR)** | **46.63%** | **51.92%** | **+5.29% on hard slices** |

### Quantitative Saliency Metric (FBAR)
$$\text{FBAR} = \frac{\sum_{(i,j) \in \text{Mask}_{\text{bird}}} \text{GradCAM++}(i,j)}{\sum_{(i,j) \in \text{Image}} \text{GradCAM++}(i,j)}$$

---

## 4. Project Structure
```text
FocusAudit/
├── notebooks/
│   └── 01_eda_and_training.ipynb   # Dataset EDA, ERM vs Debiased training & FBAR audit
├── models/
│   ├── baseline_mobilenet.pth      # Standard ERM model weights (~6 MB)
│   └── debiased_mobilenet.pth      # Group-balanced debiased model weights (~6 MB)
├── sample_images/                  # Curated test images & metadata for live demo
├── app.py                          # Interactive Streamlit Stress-Testing Dashboard
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore rules
└── README.md                       # Project documentation
```

---

## 5. Run Locally

```bash
git clone https://github.com/<your-username>/FocusAudit.git
cd FocusAudit
python -m venv venv
.\venv\Scripts\Activate   # Windows PowerShell
pip install -r requirements.txt
streamlit run app.py
```

---

## 6. References & Research Foundation
1. Sagawa et al., *"Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization"*, ICLR.
2. Chattopadhay et al., *"Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks"*, WACV.
3. Koh et al., *"WILDS: A Benchmark of in-the-Wild Distribution Shifts"*, ICML.
4. *"Unmasking the Clever Hans Effect in AI Models: Shortcut Learning, Spurious Correlations, and the Path Toward Robust Intelligence"*, Frontiers in Artificial Intelligence (2026).