import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score

df =pd.read_csv('breast_cancer.csv')
df =df.replace( '?', np.nan)
df['Class']= df['Class'].replace({2: 0, 4: 1} )
df =df.apply(pd.to_numeric, errors='coerce')
df = df.dropna()

features = [ 'Clump Thickness','Uniformity of Cell Size','Uniformity of Cell Shape','Marginal Adhesion', 'Single Epithelial Cell Size','Bare Nuclei','Bland Chromatin', 'Normal Nucleoli','Mitoses']
X = df[features]
y = df['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=25, stratify=y)

rf = RandomForestClassifier(n_estimators=100, random_state=25)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
precision_rf = precision_score(y_test, y_pred_rf, zero_division=0)
recall_rf = recall_score(y_test, y_pred_rf, zero_division=0)
f1_rf = f1_score(y_test, y_pred_rf, zero_division=0)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
svm = SVC(kernel='rbf', C=1, gamma='scale', probability=True)
svm.fit(X_train_scaled, y_train)
y_pred_svm = svm.predict(X_test_scaled)
precision_svm = precision_score(y_test, y_pred_svm, zero_division=0)
recall_svm = recall_score(y_test, y_pred_svm, zero_division=0)
f1_svm = f1_score(y_test, y_pred_svm, zero_division=0)

lr = LogisticRegression(max_iter=1000, class_weight='balanced')
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
precision_lr = precision_score(y_test, y_pred_lr, zero_division=0)
recall_lr = recall_score(y_test, y_pred_lr, zero_division=0)
f1_lr = f1_score(y_test, y_pred_lr, zero_division=0)
algorithms = ['Random Forest', 'SVM', 'Logistic Regression']
precision_values = [precision_rf, precision_svm, precision_lr]
recall_values = [recall_rf, recall_svm, recall_lr]
f1_values = [f1_rf, f1_svm, f1_lr]

plt.figure(figsize=(8, 6))
bars = plt.bar(algorithms, precision_values,color='#B19CD9')
plt.title('Comparison of Algorithms based on Precision')
plt.xlabel('Algorithms')
plt.ylabel('Precision')
plt.ylim(0, 1.1)
plt.grid(axis='y', linestyle='--', alpha=0.3)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f'{yval:.2f}',
             ha='center', va='bottom')
plt.tight_layout()
plt.savefig('precision_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
plt.figure(figsize=(8, 6))
bars = plt.bar(algorithms, recall_values,color='#B19CD9')
plt.title('Comparison of Algorithms based on Recall')
plt.xlabel('Algorithms')
plt.ylabel('Recall')
plt.ylim(0, 1.1)
plt.grid(axis='y', linestyle='--', alpha=0.3)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f'{yval:.2f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('recall_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(8, 6))
bars = plt.bar(algorithms, f1_values,color='#B19CD9')
plt.title('Comparison of Algorithms based on F1-score')
plt.xlabel('Algorithms')
plt.ylabel('F1-score')
plt.ylim(0, 1.1)
plt.grid(axis='y', linestyle='--', alpha=0.3)
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f'{yval:.2f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('f1_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print("Precision:")
print(f"Random Forest: {precision_rf:.4f}")
print(f"SVM: {precision_svm:.4f}")
print(f"Logistic Regression: {precision_lr:.4f}")
print("\nRecall:")
print(f"Random Forest: {recall_rf:.4f}")
print(f"SVM: {recall_svm:.4f}")
print(f"Logistic Regression: {recall_lr:.4f}")
print("\nF1-score:")
print(f"Random Forest: {f1_rf:.4f}")
print(f"SVM: {f1_svm:.4f}")
print(f"Logistic Regression: {f1_lr:.4f}")