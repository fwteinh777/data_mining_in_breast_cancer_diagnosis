import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split 
from sklearn import metrics
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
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


#create and train the classifier
classifier=DecisionTreeClassifier(criterion='entropy',class_weight='balanced' ,max_depth=4,random_state=25)
classifier.fit(x_train,y_train)
probability=classifier.predict_proba(x_test)[:, 1]
y_prediction=(probability >= 0.3).astype(int)

#evaluate the results of the algorithm
print('recall:',metrics.recall_score(y_test,y_prediction))
print('precision:',metrics.precision_score(y_test,y_prediction))
print('F1-score:', metrics.f1_score(y_test,y_prediction))

plt.figure(figsize=(14,6))
plot_tree(
    classifier,
    feature_names=given,
    class_names=['0','1'],
    filled=True,
    rounded=True,
    fontsize=7
)
plt.show()

ConfusionMatrixDisplay.from_predictions(
    y_test,y_prediction,cmap='Purples'
)
plt.show()