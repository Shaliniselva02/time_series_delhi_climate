# ================================
# Time Series Analysis on Delhi Climate Data
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose # type: ignore
from statsmodels.tsa.stattools import adfuller # type: ignore
from statsmodels.tsa.arima.model import ARIMA # type: ignore
import warnings
warnings.filterwarnings("ignore")

# -------------------------------
# Load datasets
# -------------------------------
train = pd.read_csv("C:/Users/rksra/Downloads/archive (3)/DailyDelhiClimateTrain.csv")
test = pd.read_csv("C:/Users/rksra/Downloads/archive (3)/DailyDelhiClimateTest.csv")

# Combine train and test
data = pd.concat([train, test])

# Convert date column
data['date'] = pd.to_datetime(data['date'])
data.set_index('date', inplace=True)

# Sort by date
data = data.sort_index()

print(data.head())
print(data.info())

# -------------------------------
# Select one variable for analysis
# (Mean Temperature)
# -------------------------------
ts = data['meantemp']

# -------------------------------
# Plot Time Series
# -------------------------------
plt.figure(figsize=(12,5))
plt.plot(ts, label='Mean Temperature')
plt.title("Daily Mean Temperature - Delhi")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.show()

# -------------------------------
# Seasonal Decomposition
# -------------------------------
decomposition = seasonal_decompose(ts, model='additive', period=365)

decomposition.plot()
plt.show()

# -------------------------------
# Stationarity Check (ADF Test)
# -------------------------------
def adf_test(series):
    result = adfuller(series.dropna())
    print("ADF Statistic:", result[0])
    print("p-value:", result[1])
    if result[1] <= 0.05:
        print("✔ Series is stationary")
    else:
        print("✘ Series is NOT stationary")

adf_test(ts)

# -------------------------------
# Differencing if needed
# -------------------------------
ts_diff = ts.diff().dropna()
adf_test(ts_diff)

# -------------------------------
# ARIMA Model
# -------------------------------
model = ARIMA(ts, order=(2,1,2))
model_fit = model.fit()

print(model_fit.summary())

# -------------------------------
# Forecasting
# -------------------------------
forecast_steps = 30
forecast = model_fit.forecast(steps=forecast_steps)

# Plot Forecast
plt.figure(figsize=(12,5))
plt.plot(ts, label="Original")
plt.plot(forecast, label="Forecast", color="red")
plt.title("30-Day Temperature Forecast")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.show()
