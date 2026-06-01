import pandas as pd
import numpy as np

from sklearn.preprocessing import (
    StandardScaler,
    OrdinalEncoder
)

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

df = pd.read_csv("employee_data.csv")

print("="*50)
print("ORIGINAL DATASET")
print("="*50)

print(df.head())
print("\nShape :", df.shape)

print("\nMissing Values Before")
print(df.isnull().sum())

df["Age"] = df["Age"].fillna(df["Age"].median())

print("\nMissing Values After")
print(df.isnull().sum())

print("\nDuplicate Rows :", df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("Shape After Duplicate Removal :", df.shape)

Q1 = df["Salary"].quantile(0.25)
Q3 = df["Salary"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[
    (df["Salary"] >= lower) &
    (df["Salary"] <= upper)
]

print("\nShape After Outlier Removal :", df.shape)

df["Age"] = df["Age"].astype(int)
df["Experience"] = df["Experience"].astype(int)

print("\nData Types")
print(df.dtypes)

print("\nSkewness Before")
print(df[["Salary"]].skew())

df["Salary"] = np.log1p(df["Salary"])

print("\nSkewness After")
print(df[["Salary"]].skew())

ordinal = OrdinalEncoder(
    categories=[["Low", "Medium", "High"]]
)

df["PerformanceRating"] = ordinal.fit_transform(
    df[["PerformanceRating"]]
)

df = pd.get_dummies(
    df,
    columns=[
        "Gender",
        "Department",
        "EducationLevel",
        "City"
    ],
    drop_first=True
)

df.drop(
    columns=["EmployeeID", "Name"],
    inplace=True
)

scaler = StandardScaler()

numeric_cols = [
    "Age",
    "Salary",
    "Experience"
]

df[numeric_cols] = scaler.fit_transform(
    df[numeric_cols]
)

print("\n")
print("="*50)
print("CLEANED DATASET")
print("="*50)

print(df.head())

print("\n")
print("="*50)
print("CLASSIFICATION MODELS")
print("="*50)

X = df.drop("PerformanceRating", axis=1)
y = df["PerformanceRating"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)

classification_models = {
    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(random_state=42),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
}

for name, model in classification_models.items():

    print("\n")
    print("="*50)
    print(name)
    print("="*50)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\nAccuracy :",
          accuracy_score(y_test, y_pred))

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report")
    print(classification_report(y_test, y_pred))

print("\n")
print("="*50)
print("REGRESSION MODELS")
print("="*50)

reg_df = df.copy()

X_reg = reg_df.drop("Salary", axis=1)
y_reg = reg_df["Salary"]

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg,
    y_reg,
    test_size=0.30,
    random_state=42
)

regression_models = {
    "Linear Regression":
        LinearRegression(),

    "Decision Tree Regressor":
        DecisionTreeRegressor(
            random_state=42
        ),

    "Random Forest Regressor":
        RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
}

for name, model in regression_models.items():

    print("\n")
    print("="*50)
    print(name)
    print("="*50)

    model.fit(
        X_train_reg,
        y_train_reg
    )

    y_pred = model.predict(
        X_test_reg
    )

    mae = mean_absolute_error(
        y_test_reg,
        y_pred
    )

    mse = mean_squared_error(
        y_test_reg,
        y_pred
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test_reg,
        y_pred
    )

    print("MAE  :", mae)
    print("MSE  :", mse)
    print("RMSE :", rmse)
    print("R2   :", r2)

df.to_csv(
    "cleaned_employee_data.csv",
    index=False
)

print("\nCleaned dataset saved successfully.")