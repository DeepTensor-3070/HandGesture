import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# Load collected CSV
df = pd.read_csv("gesture_data.csv")
X = df.iloc[:, 1:].values
y = df.iloc[:, 0].values

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train classifier
clf = RandomForestClassifier(n_estimators=200)
clf.fit(X_train, y_train)

# Test accuracy
print("Accuracy:", clf.score(X_test, y_test))

# Save model and label encoder
joblib.dump(clf, "gesture_model.pkl")
joblib.dump(le, "label_encoder.pkl")
print("Model saved as 'gesture_model.pkl' and 'label_encoder.pkl'")
