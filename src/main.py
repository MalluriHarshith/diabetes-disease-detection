import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
data = pd.read_csv("data/diabetes.csv")

# Count Plot
sns.countplot(x="Outcome", data=data)
plt.title("Diabetes Distribution (0 = No, 1 = Yes)")
plt.savefig("images/countplot.png")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.savefig("images/correlation_heatmap.png")
plt.show()

# Box Plot(Glucose vs Diabetes)
sns.boxplot(x="Outcome", y="Glucose", data=data)
plt.savefig("images/boxplot_glucose.png")
plt.title("Glucose vs Diabetes")
plt.show()

# Box Plot(BMI vs Diabetes)
sns.boxplot(x="Outcome", y="BMI", data=data)
plt.title("BMI vs Diabetes")
plt.savefig("images/boxplot_bmi.png")
plt.show()

# Histogram(Age Distribution)
sns.histplot(data["Age"], bins=20, kde=True)
plt.savefig("images/histogram_age.png")
plt.title("Age Distribution")
plt.show()

# Split features
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X = scaler.fit_transform(X)
# Convert back to DataFrame (important for feature names)
X = pd.DataFrame(X, columns=data.drop("Outcome", axis=1).columns)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Logistic Regression Model Training and Accuracy Prediction
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Logistic Regression Accuracy :", accuracy_score(y_test, y_pred))

# Feature Importance
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.coef_[0]
})
feature_importance = feature_importance.sort_values(by="Importance", ascending=False)
sns.barplot(x="Importance", y="Feature", data=feature_importance)
plt.title("Feature Importance")
plt.savefig("images/feature_importance.png")
plt.show()

# KNN Model Training and Accuracy Prediction
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)
print("KNN Accuracy:", accuracy_score(y_test, knn_pred))

# Decision Tree Model Training and Accuracy Prediction
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
print("Decision Tree Accuracy:", accuracy_score(y_test, dt_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig("images/confusion_matrix.png")
plt.show()

# Sample prediction
sample = pd.DataFrame({
    "Pregnancies": [2],
    "Glucose": [120],
    "BloodPressure": [70],
    "SkinThickness": [20],
    "Insulin": [85],
    "BMI": [30.5],
    "DiabetesPedigreeFunction": [0.5],
    "Age": [25]
})

prediction = model.predict(sample)

print("Sample Prediction with sample test Data:")
if prediction[0] == 1:
    print("Diabetic")
else:
    print("Not Diabetic")

# Save Model
import os
import pickle

os.makedirs("models", exist_ok=True)

with open("models/diabetes_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully!")