from sklearn.naive_bayes import GaussianNB
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn import metrics
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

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


gaussian=GaussianNB()
gaussian.fit(x_train,y_train)
probability = gaussian.predict_proba(x_test)[:, 1]
y_predictions = (probability >= 0.3).astype(int)

print('recall:',metrics.recall_score(y_predictions,y_test))
print('precision:',metrics.precision_score(y_test,y_predictions))
print('F1-score:', metrics.f1_score(y_test,y_predictions))

ConfusionMatrixDisplay.from_predictions(
    y_test,y_predictions,cmap='Purples'
)
plt.show()