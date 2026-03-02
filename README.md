
---

# 🏆 SemEval-2026 Task 9 Subtask 1: Bengali Polarization Detection (5th Place)

This repository contains the official code for our **5th Place** solution in **SemEval-2026 Task 9 Subtask 1** for the **Bengali** language.

Our approach focuses on identifying polarizing content in Bengali text. We utilize a highly optimized, heavily modified ensemble pipeline built on top of **BanglaBERT Large** (`csebuetnlp/banglabert`), achieving a top-tier Macro F1 score of **84.63** on the official competition leaderboard.

## 🚀 Key Pipeline Features

Our final submission moves beyond standard fine-tuning by incorporating several advanced techniques to handle class imbalance, model calibration, and edge-case predictions:

* **F1² Weighted 5-Fold Ensemble:** We train 5 separate models using Stratified K-Fold cross-validation. Instead of a simple average, the final predictions are aggregated using an ensemble weighted by the squared Macro F1 score of each fold.
* **Dynamic Class Weighting:** Implemented custom class weights inside the `CrossEntropyLoss` function to combat dataset imbalance directly during backpropagation.
* **Probability Calibration (Temperature Scaling):** Applied a mild temperature scaling (T=1.3) to the output logits to ensure the model's confidence scores reflect true probabilities, smoothing the mean confidence from 0.87 down to a more realistic 0.82.
* **Sane Threshold Tuning:** Instead of defaulting to a 0.5 decision boundary, we swept a "sane range" (0.45 to 0.60) on the Dev set, finding the absolute optimal decision boundary at **0.49**.
* **Smart Post-Processing:** Applied a targeted, non-aggressive heuristic layer on top of the model's predictions. This includes:
* Forcing high-confidence (>0.85) polarized logits to class 1.
* Rescuing low-confidence (<0.65) predictions using a curated list of extreme Bengali polarization keywords (e.g., "শত্রু", "দুশমন", "চরমপন্থী").
* Re-evaluating borderline predictions (± 0.05 from the threshold) based on keyword density.



## 📊 Results & Performance

### 🏆 Official Leaderboard (Test Set)

* **Macro F1 Score:** 84.63
* **Rank:** 5th Place (Bengali)

### 📈 Internal Validation (Dev Set)

* **Optimal Threshold:** 0.49
* **Accuracy:** 0.8554
* **Macro F1:** 0.8523

**Per-Class Dev Performance:**
| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| Non-Polarized (0) | 0.88 | 0.86 | 0.87 | 96 |
| Polarized (1) | 0.82 | 0.84 | 0.83 | 70 |

## 🛠️ Setup & Execution

**1. Clone the repository:**

```bash
git clone https://github.com/Shuvodwip/SemEval-2026-Task-9-Subtask-1.git
cd SemEval-2026-Task-9-Subtask-1

```

**2. Install dependencies:**
Make sure you have PyTorch installed, then install the required text processing libraries:

```bash
pip install pandas numpy scikit-learn transformers scipy

```

**3. Run the pipeline:**
Ensure your dataset paths in the script are pointing to the correct local or Kaggle directories, then execute:

```bash
python banglabert_pipeline.py

```

*Note: The script requires a GPU with at least 15GB of VRAM (e.g., Tesla T4, RTX 3090, or Kaggle/Colab environments).*

## 📁 Repository Structure

* `banglabert_pipeline.py`: The main execution script containing the Dataset class, Trainer logic, calibration, threshold tuning, and post-processing functions.
* `subtask_1/pred_ben.csv`: The generated predictions file formatted for Codabench submission.

---
