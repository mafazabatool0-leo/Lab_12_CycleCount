# CycleCount — Bike Demand Forecasting and Capacity Alert

**Course:** CS-402L Data Science Lab — Lab 12  
**Project:** Building and Testing a Streamlit Prediction Website

## Problem
A bike-rental team needs an hourly estimate of rental demand and a separate alert when demand may reach 100 rentals. The threshold is the lab's bicycle example and represents a planning assumption, not a universal capacity limit.

## Dataset
UCI Bike Sharing Dataset: https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset  
The hourly file (`hour.csv`) contains hourly rental counts and weather/calendar conditions from 2011–2012. Download is handled by `train_model.py` on first run and saved to `data/hour.csv`.

Citation: Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894.

## Models
- Regression: Linear Regression predicts hourly rentals. Its validation MAE is compared with a baseline that always predicts the training median.
- Classification: Logistic Regression, Decision Tree, Random Forest and SVM are compared. Recall is the primary selection metric because missing a high-demand period may be costly. Precision is used as a tie-breaker.
- Data is split into train, validation and test partitions. The same partitions are used for all classifiers. Preprocessing is fitted inside each pipeline using training data only.
- `casual`, `registered`, `cnt`, and `instant` are not used as input features. This avoids target leakage.

## Setup
```bash
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```
Open the local address printed by Streamlit.

## Files
- `train_model.py`: downloads data, investigates it, trains and evaluates models, saves both pipelines.
- `app.py`: pastel-themed Streamlit prediction page.
- `Lab12_Bike_Demand.ipynb`: notebook version of the investigation and model training.
- `model/models.joblib`: generated model bundle (created after training).
- `data/hour.csv`: downloaded dataset (created after first training run).

## Demonstration checks
Record three checks during the browser demonstration:
1. A set of conditions for which the predicted demand is below 100.
2. A set of conditions for which the predicted demand is at or above 100.
3. An invalid entry (for example, if testing a separate validation form, leave a required value blank or enter an out-of-range value).

The app's sliders and select boxes constrain values to their allowed ranges. For the invalid-input demonstration, document that the widgets prevent out-of-range values before submission.

## Limitation
The source data represents one bike-sharing system in 2011–2012. Weather patterns, local transport habits, fleet size and current demand may differ. Predictions should be checked against local operational data.

## Important
The model file is generated locally by `train_model.py`; it is not included in source control. Do not commit virtual environments or private data.
