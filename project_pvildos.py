import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

df = pd.read_csv('warehouse_messy_data.csv')

# 2. Remove whitespace from string columns
df['Product Name'] = df['Product Name'].str.strip()
df['Category'] = df['Category'].str.strip()
df['Supplier'] = df['Supplier'].str.strip()
df['Status'] = df['Status'].str.strip()

'''Fix data type issues for Quantity and Price columns and create a new column 
for how many days ago the last restock happened.'''

df['Quantity'] = df['Quantity'].replace({'two hundred': 200})
df['Price'] = df['Price'].astype(str).str.replace(r'[^\d.\-]', '', regex=True)

df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')

df['Last Restocked'] = pd.to_datetime(df['Last Restocked'], format='%d/%m/%Y', errors='coerce')
reference_date = df['Last Restocked'].max()
df['Days_Since_Restocked'] = (reference_date - df['Last Restocked']).dt.days

# Revenue per sale

df = df.dropna(subset=['Quantity', 'Price'])
df['Revenue'] = df['Price'] * df['Quantity']

'''Price and Quantity are EXCLUDED from features because
 including either would leak the answer directly into the inputs.'''
X = df.drop(columns=['Revenue', 'Price', 'Quantity', 'Product ID', 'Location', 'Last Restocked'])
y = df['Revenue']

numeric_features = ['Days_Since_Restocked']
categorical_features = ['Product Name', 'Category', 'Warehouse', 'Supplier', 'Status']

'''We keep the Category labels for the test rows too, so predictions can later
be aggregated by category.'''

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

test_categories = X_test['Category'].reset_index(drop=True)

# Preprocessing pipelines for numeric and categorical features
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Which models will be used
models = {
    'Linear Regression': Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ]),
    'Random Forest Regressor': Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(random_state=42))
    ]),
    'Gradient Boosting Regressor': Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', GradientBoostingRegressor(random_state=42))
    ])
}

# Training, prediction, and evaluation loop for each model
results = []
test_predictions = {}  

for name, pipeline in models.items(): 

    pipeline.fit(X_train, y_train)

    P_train = pipeline.predict(X_train)
    P_test = pipeline.predict(X_test)

    test_predictions[name] = P_test

    mae_train = mean_absolute_error(y_train, P_train)
    mae_test = mean_absolute_error(y_test, P_test)

    rmse_train = np.sqrt(mean_squared_error(y_train, P_train))
    rmse_test = np.sqrt(mean_squared_error(y_test, P_test))

    results.append({
        'Model': name,
        'Train MAE': mae_train,
        'Test MAE': mae_test,
        'Train RMSE': rmse_train,
        'Test RMSE': rmse_test
    })

    print(f"\n{name}")
    print(f"  MAE Train: {mae_train:.2f} | Test: {mae_test:.2f}")
    print(f"  RMSE Train: {rmse_train:.2f} | Test: {rmse_test:.2f}")

results_df = pd.DataFrame(results).set_index('Model')
print("\nSummary:\n", results_df)

# Visualisation of MAE and RMSE in a single combined chart
fig, ax1 = plt.subplots(figsize=(12, 7))

model_names = results_df.index.tolist()
x = np.arange(len(model_names))
bar_width = 0.2

ax1.bar(x - 1.5 * bar_width, results_df['Train MAE'], bar_width,
        label='Train MAE', color='#4C72B0')
ax1.bar(x - 0.5 * bar_width, results_df['Test MAE'], bar_width,
        label='Test MAE', color='#DD8452')
ax1.bar(x + 0.5 * bar_width, results_df['Train RMSE'], bar_width,
        label='Train RMSE', color='#55A868', alpha=0.7)
ax1.bar(x + 1.5 * bar_width, results_df['Test RMSE'], bar_width,
        label='Test RMSE', color='#C44E52', alpha=0.7)

ax1.set_xlabel('Model')
ax1.set_ylabel('Error (Revenue Units) — MAE / RMSE')
ax1.set_xticks(x)
ax1.set_xticklabels(model_names, rotation=15)
ax1.grid(axis='y', linestyle='--', alpha=0.5)
ax1.legend(loc='upper left', bbox_to_anchor=(1.02, 1))

plt.title('Model Comparison: MAE and RMSE — Revenue Prediction (Train vs Test)')
plt.tight_layout()
plt.show()


'''This answers the original question ("which category has the higher profit")
using the best model's predictions on unseen data, compared against actual revenue.'''

best_model_name = results_df['Test MAE'].idxmin()
print(f"\nBest model by Test MAE: {best_model_name}")

category_rollup = pd.DataFrame({
    'Category': test_categories,
    'Actual_Revenue': y_test.reset_index(drop=True),
    'Predicted_Revenue': test_predictions[best_model_name]
})

category_summary = (
    category_rollup.groupby('Category')
    .agg(
        Actual_Total_Revenue=('Actual_Revenue', 'sum'),
        Predicted_Total_Revenue=('Predicted_Revenue', 'sum'),
        Num_Test_Sales=('Actual_Revenue', 'count')
    )
    .sort_values('Predicted_Total_Revenue', ascending=False)
)

print(f"\nPredicted vs Actual Revenue by Category (test set, using {best_model_name}):\n")
print(category_summary.round(2))

# Visualise predicted vs actual revenue by category
fig, ax = plt.subplots(figsize=(10, 6))
cat_x = np.arange(len(category_summary))
cat_bar_width = 0.35

ax.bar(cat_x - cat_bar_width / 2, category_summary['Actual_Total_Revenue'],
       cat_bar_width, label='Actual Revenue', color='#4C72B0')
ax.bar(cat_x + cat_bar_width / 2, category_summary['Predicted_Total_Revenue'],
       cat_bar_width, label='Predicted Revenue', color='#DD8452')

ax.set_xlabel('Category')
ax.set_ylabel('Total Revenue (Test Set)')
ax.set_xticks(cat_x)
ax.set_xticklabels(category_summary.index, rotation=20)
ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.legend()

plt.title(f'Predicted vs Actual Revenue by Category ({best_model_name})')
plt.tight_layout()
plt.show()