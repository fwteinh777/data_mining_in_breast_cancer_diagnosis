import pandas as pd
import numpy as np

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

df=pd.read_csv('breast_cancer.csv')
df=df.replace('?',np.nan)

df['Class'] = df['Class'].replace({2: 0, 4: 1})
df = df.apply(pd.to_numeric, errors='coerce')
df=df.dropna()
df=df.drop_duplicates()

#split on train and test data
given=['Clump Thickness',
    'Uniformity of Cell Size',
    'Uniformity of Cell Shape',
    'Marginal Adhesion',
    'Single Epithelial Cell Size',
    'Bare Nuclei',
    'Bland Chromatin',
    'Normal Nucleoli',
    'Mitoses']
x=df[given]
y=df['Class']
x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.7,random_state=25,stratify=y)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

svm = SVC( kernel='rbf', C=1, gamma='scale',probability=True)
svm.fit(x_train_scaled, y_train)
y_pred = svm.predict(x_test_scaled)

print("\nSVM Results")
print("Recall:", recall_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))
ConfusionMatrixDisplay.from_predictions(
    y_test,y_pred,cmap='Purples'
)
plt.show()

def predict_risk(values):
    new_data=pd.DataFrame([values],columns=given)
    risk=svm.predict_proba(new_data)[0,1]
    return risk

