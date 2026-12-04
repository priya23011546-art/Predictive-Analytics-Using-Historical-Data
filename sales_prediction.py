import pandas as pd

# Load Dataset
df = pd.read_csv(
    "sales_data_sample.csv",
    encoding="cp1252"
)

# Convert ORDERDATE to datetime
df["ORDERDATE"] = pd.to_datetime(
    df["ORDERDATE"],
    errors="coerce"
)

# Check duplicate records
print("Duplicate Records:", df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Check missing values
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# Display cleaned dataset
print("\nCleaned Dataset:")
print(df.head())

# Dataset shape
print("\nFinal Dataset Shape:")
print(df.shape)
# Handle Missing Values
df["ADDRESSLINE2"] = df["ADDRESSLINE2"].fillna("Not Available")
df["STATE"] = df["STATE"].fillna("Not Available")
df["POSTALCODE"] = df["POSTALCODE"].fillna("Not Available")
df["TERRITORY"] = df["TERRITORY"].fillna("Not Available")

# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())
# Prepare Monthly Sales Data

df["ORDERDATE"] = pd.to_datetime(df["ORDERDATE"])

monthly_sales = df.groupby(
    df["ORDERDATE"].dt.to_period("M")
)["SALES"].sum()

monthly_sales = monthly_sales.reset_index()

monthly_sales["ORDERDATE"] = monthly_sales["ORDERDATE"].astype(str)

print("\nMonthly Sales Data:")
print(monthly_sales)

print("\nTotal Months:", len(monthly_sales))
import matplotlib.pyplot as plt

# Historical Monthly Sales Graph

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_sales["ORDERDATE"],
    monthly_sales["SALES"],
    marker="o"
)

plt.title("Historical Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Total Sales")

plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()

plt.savefig("graphs/historical_sales.png")

plt.show()
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Prepare Features

monthly_sales["ORDERDATE"] = pd.to_datetime(
    monthly_sales["ORDERDATE"]
)

monthly_sales["Month_Index"] = range(len(monthly_sales))

monthly_sales["Month_Number"] = (
    monthly_sales["ORDERDATE"].dt.month
)

# Convert Month Number into separate columns
month_features = pd.get_dummies(
    monthly_sales["Month_Number"],
    prefix="Month",
    dtype=int
)

X = pd.concat(
    [monthly_sales[["Month_Index"]], month_features],
    axis=1
)

y = monthly_sales["SALES"]

# Split Data
X_train = X.iloc[:23]
X_test = X.iloc[23:]

y_train = y.iloc[:23]
y_test = y.iloc[23:]

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nIMPROVED MODEL EVALUATION")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)
# Future Sales Prediction

# Train model using all historical data
model.fit(X, y)

# Generate next 6 months
future_dates = pd.date_range(
    start=monthly_sales["ORDERDATE"].max() + pd.DateOffset(months=1),
    periods=6,
    freq="MS"
)

# Prepare future features
future_data = pd.DataFrame({
    "Month_Index": range(len(monthly_sales), len(monthly_sales) + 6),
    "Month_Number": future_dates.month
})

future_month_features = pd.get_dummies(
    future_data["Month_Number"],
    prefix="Month",
    dtype=int
)

future_month_features = future_month_features.reindex(
    columns=month_features.columns,
    fill_value=0
)

future_X = pd.concat(
    [
        future_data[["Month_Index"]],
        future_month_features
    ],
    axis=1
)

# Predict Future Sales
future_predictions = model.predict(future_X)

# Display Results
future_results = pd.DataFrame({
    "Month": future_dates.strftime("%Y-%m"),
    "Predicted_Sales": future_predictions
})

print("\nFUTURE SALES PREDICTION")
print(future_results)
# Actual vs Future Predicted Sales Graph

plt.figure(figsize=(12, 6))

# Historical Actual Sales
plt.plot(
    monthly_sales["ORDERDATE"],
    monthly_sales["SALES"],
    marker="o",
    label="Actual Sales"
)

# Future Predicted Sales
plt.plot(
    future_dates,
    future_predictions,
    marker="o",
    linestyle="--",
    label="Predicted Sales"
)

plt.title("Actual vs Future Predicted Sales")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("graphs/future_sales_prediction.png")
plt.show()
# Save Prediction Results

monthly_sales.to_csv(
    "output/monthly_historical_sales.csv",
    index=False
)

future_results.to_csv(
    "output/future_sales_predictions.csv",
    index=False
)

print("\nOutput files saved successfully!")