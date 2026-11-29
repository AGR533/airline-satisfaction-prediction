# Airline Passenger Satisfaction — Analysis, Prediction App & API

Predicting whether an airline passenger is satisfied from their profile and service ratings,
using ~130,000 survey responses. Includes a full analysis notebook, a Streamlit app, a FastAPI
prediction API and a browser-based predictor.

**Live dashboard:** https://airline-satisfaction-prediction.vercel.app

## Research Question

Which passenger and service factors most strongly predict whether a passenger is satisfied or
dissatisfied, and can this be predicted reliably enough to act on?

## Why This Matters

Airlines collect satisfaction survey data but often analyze it only after the fact. This project
turns that data into a predictive tool: given a passenger's profile and service ratings, it
estimates their likely satisfaction — and shows which service areas most affect it.

## Dataset

- File: `airline_passenger_satisfaction.csv` (public airline passenger satisfaction survey dataset)
- 129,880 rows, 24 columns: demographics, trip details, 14 service ratings (0–5 scale), and the
  target `Satisfaction` (Satisfied / Neutral or Dissatisfied)
- Class balance: 43.4% satisfied, 56.6% neutral or dissatisfied

## Methodology

1. **Data cleaning** — filled 393 missing Arrival Delay values with the median (the column has
   extreme outliers that would skew the mean).
2. **Exploratory data analysis** — shape, dtypes, duplicates, target balance, and distributions
   across Age, Class, Customer Type and Type of Travel.
3. **Visualization** — histograms, bar charts, boxplots and a correlation heatmap.
4. **Statistical testing**
   - Chi-square: Class vs Satisfaction is significant (χ² ≈ 32,906, p < 0.001)
   - Independent t-test: satisfied passengers are significantly older (t ≈ 48.76, p < 0.001)
5. **Modeling** — six classifiers compared: XGBoost, Random Forest, AdaBoost,
   Logistic Regression, KNN and SVC.
6. **Fair evaluation (notebook section 9)** — stratified 80/20 split, scikit-learn `Pipeline`s with
   `StandardScaler` for the distance/margin-based models, 5-fold stratified cross-validation,
   F1, ROC-AUC, confusion matrix and feature importance.

## Results

Test set: 25,976 passengers. Baseline (always predicting "dissatisfied"): 56.6%.

| Model               | Accuracy | Precision | Recall | F1    | ROC-AUC |
| ------------------- | -------- | --------- | ------ | ----- | ------- |
| **XGBoost**         | **96.5%**| 97.3%     | 94.5%  | 95.9% | 99.5%   |
| Random Forest       | 96.3%    | 97.2%     | 94.1%  | 95.6% | 99.4%   |
| SVC (scaled)        | 94.5%    | 94.8%     | 92.5%  | 93.6% | 98.4%   |
| KNN (scaled)        | 92.9%    | 96.6%     | 86.8%  | 91.4% | 97.8%   |
| AdaBoost            | 92.5%    | 92.0%     | 90.8%  | 91.4% | 97.6%   |
| Logistic Regression | 87.7%    | 87.2%     | 84.1%  | 85.6% | 93.0%   |

**XGBoost 5-fold cross-validation:** 96.2% ± 0.1% accuracy, 95.6% F1, 99.5% ROC-AUC — the result
is stable across splits, not a lucky test set.

**Effect of scaling:** in the first comparison only Logistic Regression was scaled, and KNN (74.7%)
and SVC (59.8%) looked weak. With proper scaling pipelines they reach 92.9% and 94.5% — the gap was
caused by unscaled features, not by the algorithms. (SVC is trained on a stratified 20,000-row
sample of the training set because RBF-kernel SVC scales poorly with data size.)

## Key Findings

- **Online Boarding is the strongest driver** — about 42% of XGBoost's feature importance, and the
  biggest rating gap between satisfied (4.03) and dissatisfied (2.66) passengers.
- **Travel type and class matter a lot:** business travellers are 58% satisfied vs 10% for personal
  travel; Business class 69% vs Economy 19%.
- **In-flight Wifi and Entertainment** are the next most important service factors.
- **Returning customers** are about twice as likely to be satisfied as first-time flyers (48% vs 24%).
- **Delays matter less than service quality:** average arrival delay is 12.5 min for satisfied vs
  17.0 min for dissatisfied passengers.

## Prediction App & API

The trained XGBoost model is served three ways:

- **Streamlit app (`app.py`)** — interactive demo with prediction, model comparison, service rating
  gaps and feature importance.
- **REST API (`api.py`, FastAPI)** — exposes the model as an endpoint; shared encoding logic lives in
  `model_utils.py`.
- **Browser predictor (`predictor.html`)** — calls the API's `/predict` endpoint.

| Method | Route      | Description                                                                 |
| ------ | ---------- | --------------------------------------------------------------------------- |
| `POST` | `/predict` | Passenger profile + service ratings as JSON → `{prediction, satisfied, confidence}` |
| `GET`  | `/health`  | Health check                                                                |
| `GET`  | `/docs`    | Interactive API documentation (Swagger UI)                                  |

Example request:

    curl -X POST http://127.0.0.1:8000/predict \
      -H "Content-Type: application/json" \
      -d '{"Class":"Business","Customer Type":"Returning","Type of Travel":"Business","Online Boarding":5,"Seat Comfort":5}'

## How to Run

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

| What | Command |
| --- | --- |
| Analysis notebook | `jupyter lab` → open `airline_analysis.ipynb` |
| Streamlit app | `streamlit run app.py` |
| Prediction API | `uvicorn api:app --reload` (docs at http://127.0.0.1:8000/docs) |
| Browser predictor | start the API, then open `predictor.html` |

## Project Structure

    airline_analysis.ipynb            analysis, modeling and fair evaluation
    airline_passenger_satisfaction.csv
    app.py                            Streamlit app
    api.py, model_utils.py            FastAPI prediction API
    predictor.html                    browser front end for the API
    index.html, script.js, styles.css, stats.json   dashboard page
    satisfaction_model.pkl, model_columns.pkl       trained model + feature list
    vercel.json, railway.json, Procfile, requirements-api.txt   deployment configs

## Tools

Python · pandas · NumPy · SciPy · scikit-learn · XGBoost · matplotlib · seaborn · Plotly ·
Streamlit · FastAPI · joblib

## Reflection

- **What was easy:** exploratory analysis and visualization, since the dataset was clean and
  well-structured.
- **What was challenging:** handling encoded/text columns consistently across cleaning,
  visualization and modeling — and realising that the weak KNN/SVC scores came from missing
  feature scaling, not the models themselves.

## Next Steps

- Tune XGBoost hyperparameters (e.g. `GridSearchCV` on depth and learning rate).
- Add SHAP values to explain individual predictions.
- Add authentication and request logging to the API for production use.

---

**Author:** Agrima Sharma — B.Sc. Artificial Intelligence & Data Analysis, Media Design Hochschule Berlin
· [LinkedIn](https://www.linkedin.com/in/agrima-sharma-226aab3a2/) · [GitHub](https://github.com/AGR533)
