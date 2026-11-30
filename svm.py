import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, f1_score


# Lecture de la dataset
dt = pd.read_excel('Accouchement.xls')
print(dt)
print(dt.head())
print(dt.tail())
print(dt.shape)
print(dt['PREMATURE'].unique())
print(dt.groupby('PREMATURE').size())

sns.countplot(x=dt['PREMATURE'])


# Interpretation (Déséquilbre entre les classes(Positif, Negatif) ====> Il s'agit d'une dataset Biaisée)

# Diviser les données en données d'apprentissage et données de test
X= dt.iloc[:,0:13].values
y= pd.factorize(dt['PREMATURE'])[0]
z= pd.factorize(dt['PREMATURE'])
print(z)

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=10)

# Centrage Réduction avec MinMaxScaler(): appliquer la fonction (xi-xmin)/(xmax-xmin)
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# X_test
print(X_train.shape)


# Appliquer SVM
svm = SVC()
svm.fit(X_train, y_train)
y_pred_svc_1 = svm.predict(X_test)

print(confusion_matrix(y_test, y_pred_svc_1))
print(classification_report(y_test, y_pred_svc_1))


# Poly
print("POLY: \n")

svmpoly = SVC(kernel='poly')
svmpoly.fit(X_train, y_train)
y_pred_svc_2 = svmpoly.predict(X_test)

print(confusion_matrix(y_test, y_pred_svc_2))


# LINEAR
print("LINEAR: \n")

svmlinear = SVC(kernel='linear')
svmlinear.fit(X_train, y_train)
y_pred_svc_3 = svmlinear.predict(X_test)

print(confusion_matrix(y_test, y_pred_svc_3))
print(classification_report(y_pred_svc_3, y_test))


# SIGMOID
print("SIGMOID: \n")

svmsig = SVC(kernel='sigmoid')
svmsig.fit(X_train, y_train)
y_pred_svc_4 = svmsig.predict(X_test)

print(confusion_matrix(y_test, y_pred_svc_4))
print(classification_report(y_pred_svc_4, y_test))





plt.show()
