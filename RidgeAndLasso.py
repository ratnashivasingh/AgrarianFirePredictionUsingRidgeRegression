import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV
import pickle

df = pd.read_csv('AlgarianFireSidiBelRegion.csv', on_bad_lines='skip')
df.dropna(inplace=True)
df['DC'] = pd.to_numeric(df['DC'])
df['FWI'] = pd.to_numeric(df['FWI'])
# print(df.describe())
# print(df.corr(numeric_only=True))

# plt.figure(figsize=(12,10))
#
# sns.heatmap(
#     df.corr(numeric_only=True),
#     annot=True,
#     cmap='coolwarm'
# )

# plt.show()

# ------------------ FEATURE ENGINEERING----------------
df.drop(['year', 'day', 'month'], axis=1, inplace=True)

# print(df['Classes'].unique())
df['Classes'] = df['Classes'].map({
    "not fire": 0,
    'fire': 1
})
# print(df['Classes'].unique())

# --------------------Labeling Dependent and independent variables-------------
X = df.drop(['FWI', 'Classes'], axis=1)
y = df['FWI']

# ------------------------Splitting the data------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ----------------------Standardization-------------------
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------LinearRegression------------------
lr = LinearRegression()
lr.fit(X_train, y_train)
y_predicted_lr = lr.predict(X_test)

mse_lr = mean_squared_error(y_test, y_predicted_lr)
r2_score_lr = r2_score(y_test, y_predicted_lr)
print('Linear regression metrics')
print(f"MSE: {mse_lr}")
print(f"R2 score: {r2_score_lr}")
print(" ")

plt.figure(figsize=(8, 6))

# Scatter plot of actual values
plt.scatter(y_test, y_predicted_lr, color='blue', label='Predicted Points')

# Best fit line
m, b = np.polyfit(y_test, y_predicted_lr, 1)

plt.plot(
    y_test,
    m * y_test + b,
    color='red',
    linewidth=3,
    label='Best Fit Line'
)

plt.xlabel("Actual FWI")
plt.ylabel("Predicted FWI")

plt.title("Actual vs Predicted Values")

plt.legend()

# plt.show()

# ----------------RidgeRegression-----------------------

ridge = Ridge(alpha=1)
ridge.fit(X_train, y_train)
y_predicted_ridge = ridge.predict(X_test)

mse_ridge = mean_squared_error(y_test, y_predicted_ridge)
r2_score_ridge = r2_score(y_test, y_predicted_ridge)
print("Ridge regression")
print(f"MSE: {mse_ridge}")
print(f"R2 score: {r2_score_ridge}")
print(" ")

# -----------------------LassoRegression--------------------------

lasso = Lasso(alpha=1)
lasso.fit(X_train, y_train)
y_predicted_lasso = lasso.predict(X_test)

mse_lasso = mean_squared_error(y_test, y_predicted_lasso)
r2_score_lasso = r2_score(y_test, y_predicted_lasso)
print("Lasso regression")
print(f"MSE: {mse_lasso}")
print(f"R2 score: {r2_score_lasso}")
print(" ")

# -------------------------ElasticNetregression-----------------
elastiNet = ElasticNet(alpha=1, l1_ratio=0.5)
elastiNet.fit(X_train, y_train)
y_predicted_net = elastiNet.predict(X_test)

mse_net = mean_squared_error(y_test, y_predicted_net)
r2_score_net = r2_score(y_test, y_predicted_net)
print("Elastic Net regression")
print(f"MSE: {mse_net}")
print(f"r2 score: {r2_score_net}")
print(" ")

# -------------------------CrossValidation--------------------
print("Cross validation Score")
ridge_cv_score = cross_val_score(
    Ridge(alpha=1), X_train, y_train, cv=5, scoring='r2'
)
print(f"Ridge CV: {ridge_cv_score}")
print(f"Mean cv ridge: {ridge_cv_score.mean()}")

# --------------------------hyperparameterTuning----------------
params = {
    "alpha": [0.001, 0.01, 0.1, 1, 10, 100]
}
grid = GridSearchCV(
    estimator=Ridge(), param_grid=params, scoring='r2', cv=5
)
grid.fit(X_train, y_train)
print(f"Best alpha value for ridge: {grid.best_params_}")
print(f"Best Score: {grid.best_score_}")

#------------------------Data Pickling--------------------------

pickle.dump(ridge, open('ridge.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))