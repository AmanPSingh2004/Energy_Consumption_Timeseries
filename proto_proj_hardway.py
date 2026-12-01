import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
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


state = 'Punjab'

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

if len(y) < 2:
    print("Not enough data to perform train/test split.")
else:
    train_size = int(len(y) * 0.95)
    y_train, y_test = y[:train_size], y[train_size:]
    X_train, X_test = X[:train_size], X[train_size:]

    if len(X_train) == 0 or len(X_test) == 0:
        print("Error: Empty dataset after splitting. Check the data range and filtering steps.")
    else:
        print(f"Training data size: {len(X_train)} | Test data size: {len(X_test)}")

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        sarima_model = SARIMAX(y_train, exog=X_train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7))
        sarima_fitted = sarima_model.fit(disp=False, maxiter=200)

        ridge_model = Ridge()
        ridge_model.fit(X_train_scaled, y_train)

        sarima_train_predictions = sarima_fitted.predict(start=y_train.index[0], end=y_train.index[-1], exog=X_train)

        """
        mae = mean_absolute_error(y_train, sarima_train_predictions)
        mse = mean_squared_error(y_train, sarima_train_predictions)
        rmse = np.sqrt(mse)

        print(f"Errors for SARIMA on Training Data ({state}):")
        print(f"  Mean Absolute Error (MAE): {mae:.2f}")
        print(f"  Mean Squared Error (MSE): {mse:.2f}")
        print(f"  Root Mean Squared Error (RMSE): {rmse:.2f}")


        def plot_sarima_train_vs_actual(y_train, sarima_train):
            plt.figure(figsize=(14, 7))

            # Plot actual values
            plt.plot(y_train.index, y_train, label='Actual (Train)', color='black', linestyle='-')

            # Plot SARIMA-fitted values
            plt.plot(y_train.index, sarima_train, label='SARIMA Fitted (Train)', color='blue', linestyle='--')

            # Configure plot
            plt.xlabel('Date')
            plt.ylabel('Electric Consumption (MW)')
            plt.title(f'SARIMA Fitted vs Actual for Training Data ({state})')
            plt.xticks(rotation=45)
            plt.legend()
            plt.grid()
            plt.tight_layout()
            plt.show()


        # Call the function to plot the SARIMA-fitted vs actual graph
        plot_sarima_train_vs_actual(y_train, sarima_train_predictions)
        """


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
                        'nuclear': nuclear[state].get(date, nuclear[state].mean()),  # Default to mean for future
                        'solar': solar_gen[state].get(date, solar_gen[state].mean()),  # Default to mean for future
                    }, index=[date])
                    exog_pred['dynamic_population'] = compute_population(state, date)  # Population growth calculation
                    exog_pred['Day'] = date.day
                    exog_pred['Month'] = date.month

                    # Predict using SARIMAX
                    sarima_pred = sarima_fitted.get_forecast(steps=1, exog=exog_pred).predicted_mean

                    # Predict using Ridge Regression
                    ridge_pred = ridge_model.predict(scaler.transform(exog_pred))

                    # Store results
                    results[date_str] = {
                        'SARIMAX Prediction (MW)': float(sarima_pred.iloc[0]),
                        'Ridge Prediction (MW)': float(ridge_pred[0]),
                    }
                except Exception as e:
                    results[date_str] = f"Error during prediction: {str(e)}"

            return results


        # Example future date prediction

        future_start_date = '12-12-2024'
        future_dates = pd.date_range(start=future_start_date, periods=80, freq='D').strftime('%d-%m-%Y')
        future_predictions = predict_consumption(future_dates, state)
        print(future_predictions)

        for date, preds in future_predictions.items():
            if isinstance(preds, dict):
                print(
                    f"Date: {date}, SARIMAX Prediction: {preds['SARIMAX Prediction (MW)']} MW, Ridge Prediction: {preds['Ridge Prediction (MW)']} MW")
            else:
                print(f"Date: {date}, Error: {preds}")


        def plot_future_predictions(state, future_dates, future_sarimax, future_ridge):
            plt.figure(figsize=(14, 8))

            plt.plot(future_dates, future_sarimax, label='SARIMAX Prediction (Future)', color='blue', linestyle='-')
            plt.plot(future_dates, future_ridge, label='Ridge Prediction (Future)', color='red', linestyle='-')

            plt.xlabel('Date')
            plt.ylabel('Electric Consumption (MW)')
            plt.title(f'Electric Consumption Future Predictions for {state}')
            plt.xticks(rotation=45)
            plt.legend()
            plt.grid()
            plt.tight_layout()
            plt.show()


        future_sarimax = [pred['SARIMAX Prediction (MW)'] for pred in future_predictions.values()]
        future_ridge = [pred['Ridge Prediction (MW)'] for pred in future_predictions.values()]

        plot_future_predictions(state, future_dates, future_sarimax, future_ridge)