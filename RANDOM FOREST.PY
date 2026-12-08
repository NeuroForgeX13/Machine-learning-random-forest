import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

data={
    "study_hours":[1,2,3,4,5],
    "marks":[10,15,20,30,35],
    "result":[0,0,0,1,1]
}
df=pd.DataFrame(data)
print(df)

x=df[["study_hours","marks"]]
y=df["result"]
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)
model=RandomForestClassifier( n_estimators=100,random_state=42)         #n_estimators=100 ka matlab Random Forest mein 100 Decision Trees use honge.
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Prediction:", y_pred)
print("Actual:", list(y_test))

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
new_student = [[6, 15]]
print("New Prediction:", model.predict(new_student))