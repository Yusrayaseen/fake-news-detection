# Fake News Detection

A machine learning pipeline that identifies fake news from article text. Using roughly **44,000 news articles**, the project compares four classical text-classification models and adds **Explainable AI (LIME and SHAP)** so the predictions can be interpreted.

> **Course:** Machine Learning Lab (AIL-301) · Fall 2025 · BS(AI)-5-A · Bahria University, Karachi Campus

## Approach

- **Text preprocessing:** cleaning, tokenization, stop-word removal, lemmatization, duplicate handling, and outlier removal.
- **Exploratory Data Analysis:** article-length distributions, class counts, and visual comparisons of fake vs. real news.
- **Feature extraction:** TF-IDF vectorization.
- **Models compared:**
  - Logistic Regression
  - Logistic Regression tuned with `GridSearchCV`
  - Linear SVM (`LinearSVC`)
  - Multinomial Naive Bayes
- **Evaluation:** accuracy, precision, recall, F1-score, confusion matrix, an 80/20 train–test split, and a separate 100-article hold-out set (50 real, 50 fake) for manual testing.
- **Explainability:** LIME and SHAP are used to highlight the words that most influence each model's decisions.

The report concludes that Logistic Regression and Linear SVM distinguish fake from real news with high precision using TF-IDF features, while LIME/SHAP make the decisions transparent.

## Repository Structure

```text
.
├── fake_news_detection.ipynb   # Preprocessing, EDA, model training, evaluation and XAI
├── report.pdf                  # Detailed project report
└── README.md
```

## Dataset

The project uses the **ISOT Fake News Dataset** (`Fake.csv` and `True.csv`). The dataset is **not** included in this repository — download it from Kaggle (ISOT Fake News Dataset) and either place the two CSV files in the repository root or set the environment variables below.

| Variable | Default | Purpose |
| --- | --- | --- |
| `FAKE_NEWS_CSV` | `Fake.csv` | Path to the fake-news CSV |
| `TRUE_NEWS_CSV` | `True.csv` | Path to the real-news CSV |

> The original notebook used machine-specific `G:\...` paths; these have been replaced with `os.getenv()` lookups and relative defaults. Generated files such as `manual_testing.csv` are excluded by `.gitignore`.

## Getting Started

```bash
pip install pandas numpy scikit-learn nltk matplotlib seaborn lime shap scipy
jupyter notebook fake_news_detection.ipynb
```

## Authors

- M. Waqar Azeem
- **Yusra Yaseen**
- Maira Muqadas

**Submitted to:** Miss Zahida Naz
