import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import numpy as np

elec_cons_2020 = pd.read_csv('elec_cons2020_filled.csv', parse_dates=['Date'], dayfirst=True, index_col='Date')
elec_cons_2019 = pd.read_csv('elec_cons2019_filled.csv', parse_dates=['Date'], dayfirst=True, index_col='Date')
temperature = pd.read_csv('temperature_data_2020.csv', parse_dates=['Date'], dayfirst=True, index_col='Date')
nuclear = pd.read_csv('nuclear_plants.csv', parse_dates=['Date'], dayfirst=True, index_col='Date')
solar_gen = pd.read_csv('solar_gen.csv', parse_dates=['Date'], dayfirst=True, index_col='Date')
population_2020 = pd.read_csv('population_2020.csv', parse_dates=['Date'], dayfirst=True, index_col='Date')
growth_rate = pd.read_csv('population_growth.csv')

elec_cons = pd.concat([elec_cons_2019, elec_cons_2020])

datasets = [elec_cons, temperature, nuclear, solar_gen]

for i, df in enumerate(datasets):
    datasets[i] = df[~df.index.duplicated(keep='first')]

all_dates = pd.date_range(start=min(df.index.min() for df in datasets),
                          end=max(df.index.max() for df in datasets),
                          freq='D')

for i, df in enumerate(datasets):
    datasets[i] = df.reindex(all_dates).fillna(method='ffill').fillna(method='bfill')

elec_cons, temperature, nuclear, solar_gen = datasets

def compute_population(state, date):
    base_population = population_2020[state].iloc[0]
    growth_rate_percent = growth_rate[state].iloc[0]
    years_since_base = (date - pd.Timestamp('2020-12-31')).days / 365.25
    return base_population * (1 + (growth_rate_percent / 100)) ** years_since_base

def predict_consumption(date_or_dates, state):
    if isinstance(date_or_dates, str):
        date_or_dates = [date_or_dates]

    results = {}

    for date_str in date_or_dates:
        try:
            date = pd.to_datetime(date_str, format='%d-%m-%Y')
        except ValueError:
            results[date_str] = "Invalid date format. Please use 'dd-mm-yyyy'."
            continue

        if state not in elec_cons.columns:
            results[date_str] = f"State '{state}' is not valid."
            continue

        try:
            exog_pred = pd.DataFrame({
                'temperature': temperature[state].get(date, temperature[state].mean()),
                'nuclear': nuclear[state].get(date, nuclear[state].mean()),
                'solar': solar_gen[state].get(date, solar_gen[state].mean()),
            }, index=[date])
            exog_pred['dynamic_population'] = compute_population(state, date)
            exog_pred['Day'] = date.day
            exog_pred['Month'] = date.month

            sarima_pred = sarima_fitted.get_forecast(steps=1, exog=exog_pred).predicted_mean

            ridge_pred = ridge_model.predict(scaler.transform(exog_pred))

            results[date_str] = {
                'SARIMAX Prediction (MW)': float(sarima_pred.iloc[0]),
                'Ridge Prediction (MW)': float(ridge_pred[0]),
            }
        except Exception as e:
            results[date_str] = f"Error during prediction: {str(e)}"

    return results

state = input("Enter the state name: ").strip()
date_input = input("Enter the date (dd-mm-yyyy): ").strip()

merged_exog = pd.DataFrame({
    'temperature': temperature[state],
    'nuclear': nuclear[state],
    'solar': solar_gen[state],
})
merged_exog['dynamic_population'] = merged_exog.index.to_series().apply(lambda date: compute_population(state, date))
merged_exog['Day'] = merged_exog.index.day
merged_exog['Month'] = merged_exog.index.month

y = elec_cons[state]
X = merged_exog[['temperature', 'nuclear', 'solar', 'dynamic_population', 'Day', 'Month']]

# Train/test split
if len(y) < 2:
    print("Not enough data to perform train/test split.")
else:
    train_size = int(len(y) * 0.95)
    y_train, y_test = y[:train_size], y[train_size:]
    X_train, X_test = X[:train_size], X[train_size:]

    if len(X_train) == 0 or len(X_test) == 0:
        print("Error: Empty dataset after splitting. Check the data range and filtering steps.")
    else:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        sarima_model = SARIMAX(y_train, exog=X_train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7))
        sarima_fitted = sarima_model.fit(disp=False, maxiter=200)

        ridge_model = Ridge()
        ridge_model.fit(X_train_scaled, y_train)

        prediction_result = predict_consumption([date_input], state)
        print(prediction_result)

        for date, preds in prediction_result.items():
            if isinstance(preds, dict):
                print(f"Date: {date}, SARIMAX Prediction: {preds['SARIMAX Prediction (MW)']} MW, Ridge Prediction: {preds['Ridge Prediction (MW)']} MW")
            else:
                print(f"Date: {date}, Error: {preds}")
