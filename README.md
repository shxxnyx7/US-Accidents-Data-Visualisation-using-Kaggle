# US-Accidents-Data-Visualisation-using-Kaggle
Conducted exploratory data analysis (EDA) on a Kaggle dataset of over 2 million U.S. traffic accidents. Utilized Pandas and Matplotlib for cleaning, visualization, and identifying high-risk regions and factors (weather, time, road type). Tools: Python (Pandas, Matplotlib) Key Skills: Data Cleaning • EDA • Data Visualization • Risk Analysis


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix,
accuracy_score
import xgboost as xgb

print(" Loading dataset...")
df = pd.read_csv("US_Accidents_March23.csv",
low_memory=False).sample(50000, random_state=42)
print("Dataset loaded. Shape:", df.shape)

cols = [
'Severity', 'Start_Time', 'Temperature(F)', 'Humidity(%)',
'Pressure(in)',
'Visibility(mi)', 'Wind_Speed(mph)', 'Weather_Condition',
'State', 'Junction', 'Crossing', 'Traffic_Signal', 'Sunrise_Sunset'
]
df = df[cols].dropna(subset=['Severity'])

df['Start_Time'] = pd.to_datetime(df['Start_Time'], errors='coerce')

df['hour'] = df['Start_Time'].dt.hour
df['weekday'] = df['Start_Time'].dt.dayofweek
df['month'] = df['Start_Time'].dt.month
df['is_weekend'] = (df['weekday'] >= 5).astype(int)
df['is_night'] = df['Sunrise_Sunset'].map({'Day': 0, 'Night': 1})

num_cols = ['Temperature(F)', 'Humidity(%)', 'Pressure(in)',
'Visibility(mi)', 'Wind_Speed(mph)',
'hour', 'weekday', 'month', 'is_weekend', 'is_night']
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

df = df.dropna(subset=['Weather_Condition', 'State'])

features = [
'Temperature(F)', 'Humidity(%)', 'Pressure(in)', 'Visibility(mi)',
'Wind_Speed(mph)',
'Weather_Condition', 'State',
'Junction', 'Crossing', 'Traffic_Signal',
'hour', 'weekday', 'month', 'is_weekend', 'is_night'
]
X = df[features]
y = df['Severity'] - 1

X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42, stratify=y
)

cat_cols = ['Weather_Condition', 'State', 'Junction', 'Crossing',
'Traffic_Signal']
num_cols = [c for c in X.columns if c not in cat_cols]
preprocessor = ColumnTransformer([
('cat', OneHotEncoder(handle_unknown='ignore',
sparse_output=False), cat_cols),
('num', 'passthrough', num_cols)
])

model = xgb.XGBClassifier(
n_estimators=50, # instead of 150
max_depth=6,
learning_rate=0.1,
objective='multi:softprob',
eval_metric='mlogloss',
use_label_encoder=False,
random_state=42
)

pipe = Pipeline([
('preprocess', preprocessor),
('model', model)
])

print("\n Training model...")
pipe.fit(X_train, y_train)
print(" Model trained successfully!")

y_pred = pipe.predict(X_test)
print("\n Model Evaluation:")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

print("\n Calculating feature importances...")

X_processed = preprocessor.fit_transform(X)
xgb_model = model.fit(X_processed, y)

feature_names =
list(preprocessor.named_transformers_['cat'].get_feature_names_out(cat_
cols)) + num_cols
importances = xgb_model.feature_importances_

importance_df = pd.DataFrame({'Feature': feature_names, 'Importance':
importances})
top_features = importance_df.sort_values(by='Importance',
ascending=False).head(15)
plt.figure(figsize=(8, 6))
sns.barplot(x='Importance', y='Feature', data=top_features,
palette='viridis')
plt.title('Top 15 Important Features Influencing Accident Severity')
plt.show()

plt.figure(figsize=(10, 5))
sns.countplot(x='hour', data=df, hue='Severity', palette='coolwarm')
plt.title('Accidents by Hour of Day and Severity')
plt.show()
plt.figure(figsize=(10, 5))
sns.countplot(x='weekday', data=df, hue='Severity', palette='Spectral')
plt.title('Accidents by Day of Week and Severity')

plt.show()
plt.figure(figsize=(10, 5))
sns.countplot(x='Weather_Condition', data=df,
order=df['Weather_Condition'].value_counts().head(10).index,
hue='Severity')
plt.xticks(rotation=45)
plt.title('Top Weather Conditions vs Severity')
plt.show()
print("\n Project completed successfully!")
print("You can now use this model for insights or deploy it using
Flask/Streamlit.")
