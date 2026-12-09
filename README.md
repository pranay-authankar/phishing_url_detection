# Phishing URL Detection Using Machine Learning

A B.Tech minor project that detects phishing vs. legitimate URLs using purely **URL-based (lexical and structural) machine learning features**, trained on the **UCI PhiUSIIL Phishing URL Dataset** and served through a **Streamlit** web application.

---

## Project Objectives
1. Validate and explore the UCI PhiUSIIL Phishing URL Dataset (`235,795` rows × `56` columns).
2. Avoid data leakage and unsafe live webpage scraping by extracting **22 purely lexical and security URL features** directly from each URL string (domain-level lexical features after normalizing `www.`, plus URL-wide obfuscation and query indicators).
3. Train and compare four supervised ML classifiers (**Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost**) on a stratified 80/20 train-test split.
4. Deploy the trained models in a clean **Streamlit** web application for real-time URL classification, probability scoring, and metric visualization.

---

## Folder Structure
```text
phishing_url_detection/
├── app/
│   └── app.py                          # Streamlit web interface
├── data/
│   ├── PhiUSIIL_Phishing_URL_Dataset.csv
│   └── processed/
│       ├── train.csv                   # Stratified 80% split (188,296 rows)
│       └── test.csv                    # Stratified 20% split (47,074 rows)
├── models/
│   ├── best_model.joblib               # Winning classifier (Random Forest)
│   ├── random_forest.joblib
│   ├── xgboost.joblib
│   ├── decision_tree.joblib
│   ├── logistic_regression.joblib
│   └── model_metadata.json             # Feature list, label map, and test metrics
├── notebooks/
│   └── eda_validation.py               # Data validation & EDA plot generation
├── outputs/
│   ├── eda_summary.txt
│   ├── preprocessing_summary.txt
│   ├── model_comparison.csv
│   ├── classification_reports.txt
│   └── *.png                           # EDA & evaluation charts
├── src/
│   ├── __init__.py
│   ├── feature_extraction.py           # Shared 22-feature URL lexical extractor
│   ├── preprocess.py                   # Deduplication, extraction, & 80/20 split
│   └── train_and_evaluate.py           # Training, evaluation, & chart generation
├── requirements.txt
└── README.md
```

---

## Dataset & Preprocessing Highlights
* **Raw Dataset:** `235,795` rows × `56` columns (`0` missing values, `0` infinite values).
* **Deduplication:** Removed `425` duplicate URLs (verified `0` label conflicts), leaving **`235,370` unique URLs**.
* **Why Pure URL Features?**
  * Webpage HTML columns (e.g., `LineOfCode`, `NoOfJS`, `HasFavicon`) require downloading live webpages, which is unsafe and slow for suspected phishing links.
  * Corpus-dependent columns like `URLSimilarityIndex` equal `100.00` for every legitimate sample in PhiUSIIL, which would cause target leakage.
  * Using [src/feature_extraction.py](src/feature_extraction.py) for both preprocessing and Streamlit inference guarantees zero train-serving mismatch.
* **Train/Test Split (Stratified 80/20):**
  * **Train:** `188,296` rows (`80,416` Phishing / `42.71%`, `107,880` Legitimate / `57.29%`)
  * **Test:** `47,074` rows (`20,104` Phishing / `42.71%`, `26,970` Legitimate / `57.29%`)

---

## Model Comparison Results (Held-Out Test Set)
| Model | Accuracy | ROC-AUC | Macro F1 | Phishing Precision | Phishing Recall | Phishing F1 | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Best)** | **0.9584** | **0.9757** | **0.9572** | **0.9758** | **0.9255** | **0.9500** | 8.74s |
| XGBoost | 0.9566 | 0.9747 | 0.9553 | 0.9752 | 0.9217 | 0.9477 | 2.72s |
| Decision Tree | 0.9563 | 0.9700 | 0.9550 | 0.9746 | 0.9217 | 0.9474 | 0.74s |
| Logistic Regression | 0.9351 | 0.9544 | 0.9327 | 0.9707 | 0.8745 | 0.9201 | 0.91s |

> **Dataset Limitation Note:** In PhiUSIIL, 100% of legitimate URLs are HTTPS root homepages starting with a subdomain (mostly `www.`). By stripping optional `www.` prefixes and excluding raw path length / slash counts, the models avoid false positives on legitimate deep links (e.g., GitHub repositories). However, HTTPS phishing sites hosted on clean-looking domains remain challenging edge cases.

---

## How to Run Step by Step

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run Data Validation & EDA:**
   ```bash
   python notebooks/eda_validation.py
   ```
3. **Run Preprocessing & Train/Test Split:**
   ```bash
   python -m src.preprocess
   ```
4. **Train & Evaluate Models:**
   ```bash
   python -m src.train_and_evaluate
   ```
5. **Launch the Streamlit Web App:**
   ```bash
   streamlit run app/app.py
   ```
