# Job Title Normalization (Classical ML + LLM)

This project builds a full large-scale **Job Title Normalization** system that maps messy real-world job titles  
(e.g., “Sr Data Sci, Behavioral Analytics (L6)”) into standardized **job categories** or **O\*NET occupations**.

The goal is to evaluate classical ML approaches vs. LLM-enhanced variants and measure whether LLMs actually improve performance, stability, and generalization.

---

## Project Goals

- Normalize noisy job titles into **canonical categories** (O\*NET-based or custom job families).
- Build:
  - A **classical ML baseline** (heuristics → embeddings → supervised classifier).
  - **LLM-enhanced** variants (title normalization, cluster labeling, direct classification).
- Use **public datasets only** (Kaggle, O\*NET).
- Avoid LinkedIn or any ToS-violating scraping.
- Evaluate classical vs LLM models using accuracy, top-k accuracy, macro F1, and error-type differences.
- Provide a reproducible repo with data schema, experiments, evaluation, and optional deployment.

---

## Datasets

All datasets are **public and allowed** for research use.

### Core Label Source (Canonical Taxonomy)
- **O\*NET 30.x Database**  
  - Occupation Data (SOC codes, titles)  
  - Alternate Titles  
  - Used to build canonical job families and labels.

### Job Title Text Sources
- **Kaggle — Job Titles and Description**
- **Kaggle — Online Job Posts**
- **Kaggle — Indeed Job Posting Dataset (2019)** *(used as out-of-domain test)*
- **Kaggle — Job Title Histories** *(optional robustness test)*

Need to create a unified schema for all datasets during ingestion.

---

## Label Schema Options

*still deciding on this*

---

## Data Cleaning & Pre-Processing

Example Steps:

1. Normalize whitespace, punctuation, casing.
2. Expand common abbreviations:
   - `sr` → `senior`, `sci` → `scientist`
3. Remove internal levels:  
   `(L6)`, `II`, `III`, `Staff`, `Principal` → stored separately as features.
4. Extract structured fields:
   - `seniority`, `domain`, `management_level`
5. Weak-label training data using:
   - Fuzzy match (TF-IDF or rapidfuzz)
   - Optional LLM-assisted disambiguation (validation step)

All cleaned + labeled data stored in `data/interim` and `data/processed`.

---

## Classical ML Baselines

### **1. Heuristics**
- Normalized string lookup vs O\*NET titles
- Fuzzy nearest-neighbor over TF-IDF

### **2. Embedding Classifier**
- Sentence transformers (e.g., `all-MiniLM-L6-v2`)
- Logistic Regression / Linear SVM / XGBoost
- Inputs:
  - Cleaned title
  - Optional: short description

### **3. Clustering**
- k-means or HDBSCAN on embeddings
- Assign cluster labels using majority vote
- Evaluate cluster agreement with ground truth

---

## Optional LLM-Enhanced Variants To Try

### **1. LLM-Normalized Titles**
LLM removes noise, cleans jargon, expands abbreviations.  
Pipeline:  
`raw title → LLM normalization → embed → classifier`

### **2. LLM Cluster Labeling**
Given a cluster’s example titles, LLM proposes a canonical label + O\*NET code.

### **3. LLM Direct Classification**
Few-shot prompt with taxonomy; LLM selects best-matching category.  
Evaluate top-k performance vs embedding models.

---

## Evaluation Metrics

- **Top-1 Accuracy**
- **Top-k Accuracy (k=3, 5)**
- **Macro F1**
- **Weighted F1**
- **Coverage** (for heuristic methods)

### Test Sets
- **In-domain**: held-out Kaggle samples  
- **Out-of-domain**: Indeed 2019 + historical titles

---

## Error Analysis Approach

- Confusion matrices (job families + O\*NET codes)
- Compare classical vs LLM:
  - Titles baseline gets right but LLM gets wrong (LLM degradation)
  - Titles LLM fixes
- Error slices by:
  - Seniority level
  - Title length
  - Source dataset
  - Domain (finance, data, healthcare, etc.)
- Qualitative human review of 50–100 mistakes per model.

---

## Possible Repository Structure

```text
job-title-normalization/
  README.md
  pyproject.toml / requirements.txt
  data/
    raw/
    interim/
    processed/
  notebooks/
    01_eda_titles.ipynb
    02_onet_mapping.ipynb
    03_embedding_baselines.ipynb
    04_llm_normalization.ipynb
  src/
    data/
    features/
    models/
    evaluation/
    utils/
  experiments/
    classical_baseline.yaml
    llm_preprocess_v1.yaml
    llm_direct_classification.yaml
  scripts/
    download_data.sh
    run_training.sh
    run_evaluation.sh
  api/                # optional
  streamlit_app/      # optional
