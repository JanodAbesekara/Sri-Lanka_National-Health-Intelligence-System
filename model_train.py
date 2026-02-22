import pandas as pd
import numpy as np
import lightgbm as lgb
import shap
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score

# Dataset Collection & Preprocessing
df = pd.read_csv('health_indicators_lka.csv')

# Preprocessing: Convert target to numeric and drop non-predictive rows
df['Numeric'] = pd.to_numeric(df['Numeric'], errors='coerce')
df = df.dropna(subset=['Numeric', 'GHO (DISPLAY)',
               'DIMENSION (NAME)', 'YEAR (DISPLAY)'])

le_dict = {}
X = pd.DataFrame()

# Encoding categorical features
for col, short_name in [('GHO (DISPLAY)', 'GHO'), ('DIMENSION (NAME)', 'DIMENSION')]:
    le = LabelEncoder()
    X[short_name] = le.fit_transform(df[col].astype(str))
    le_dict[short_name] = le

X['YEAR_DISPLAY'] = df['YEAR (DISPLAY)'].values
X['STARTYEAR'] = df['STARTYEAR'].values
X['ENDYEAR'] = df['ENDYEAR'].values
y = df['Numeric']

# Algorithm Selection & Training (LightGBM)
# Split: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Hyperparameters
model = lgb.LGBMRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=31,
    random_state=42
)
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"Model Performance Metrics:")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

# Explainability (SHAP)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, show=False)
plt.savefig('shap_summary.png', bbox_inches='tight')

# Save model and metadata
with open('lgb_model.pkl', 'wb') as f:
    pickle.dump({
        'model': model,
        'encoders': le_dict,
        'features': X.columns.tolist()
    }, f)

print("Training Success: 'lgb_model.pkl' and 'shap_summary.png' created.")
