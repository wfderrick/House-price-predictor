import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

data = pd.read_csv("Housing.csv")

X = data.drop(["price"], axis=1)
y = data["price"]

numerical_cols = ["area", "bedrooms", "bathrooms", "stories", "parking"]
categorical_cols = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea", "furnishingstatus"]

numerical_pipeline = Pipeline([('scaler', StandardScaler())])

categorical_pipeline = Pipeline([('encoder', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer([('num', numerical_pipeline, numerical_cols),('cat', categorical_pipeline, categorical_cols)])

pipeline = Pipeline([('preprocessor', preprocessor),('model', RandomForestRegressor())])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)

mse = mean_squared_error(y_test, predictions)
rsqr = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print(mse)
print(rsqr)
print(mae)