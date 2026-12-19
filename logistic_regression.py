import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.metrics import ConfusionMatrixDisplay

df=pd.read_csv("breast_cancer.csv")
df=df.replace('?', np.nan)
df=df.dropna()
df=df.drop_duplicates()
df['Class'] = df['Class'].astype(int).replace({2:0,4:1})

#split on train and test data
given=['Clump Thickness', 'Uniformity of Cell Size', 'Uniformity of Cell Shape', 'Marginal Adhesion', 'Single Epithelial Cell Size', 'Bare Nuclei', 'Bland Chromatin', 'Normal Nucleoli', 'Mitoses']
x=df[given].astype(float)
y=df['Class'].astype(int)
x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.7,random_state=25)

classifier= linear_model.LogisticRegression(max_iter=1000,class_weight='balanced')
classifier.fit(x_train,y_train)
probability=classifier.predict_proba(x_test)[:, 1]
y_prediction=(probability >= 0.35).astype(int)
print('recall:',metrics.recall_score(y_test,y_prediction))
print('precision:',metrics.precision_score(y_test,y_prediction))
print('F1-score:', metrics.f1_score(y_test,y_prediction))

z=classifier.decision_function(x_test)
probability=classifier.predict_proba(x_test)[:, 1]
z_curve=np.linspace(z.min(), z.max(), 300)
sigmoid=1/(1+np.exp(-z_curve))

plt.figure(figsize=(10, 6))
plt.plot(z_curve, sigmoid, color='purple',label='Sigmoid')
plt.scatter(z, probability, color='hotpink',alpha=0.5, label='Predictions')
plt.axhline(y=0.5, color='gray', linestyle='--',label='Threshold')
plt.xlabel('Log-odds')
plt.ylabel('Probability')
plt.title('Logistic Regression')
plt.legend()
plt.show()

ConfusionMatrixDisplay.from_predictions(
    y_test,y_prediction,cmap='Purples'
)
plt.show()

def predict_risk(values):
    new_data=pd.DataFrame([values],columns=given)
    risk=classifier.predict_proba(new_data)[0,1]
    return risk
