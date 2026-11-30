# comparaison

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score, confusion_matrix, classification_report, roc_curve, auc
from sklearn.svm import SVC
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier


from warnings import simplefilter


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
X_test = scaler.fit_transform(X_test)


# X_test
print(X_train.shape)


# Appliquer kNN
# Choisir le nombre de voisins optimal
simplefilter(action='ignore', category=FutureWarning)

# Initialiser une liste pour stocker les scores F1
f1_scores = []
# Calculer le F1 Score pour k entre 1 et 40
for i in range(1, 40):
    knn = KNeighborsClassifier(i)
    knn_model = knn.fit(X_train, y_train)
    pred_i = knn_model.predict(X_test)

    # Calculer le F1 Score et l'ajouter à la liste
    f1 = f1_score(y_test, pred_i, average='weighted')  # Vous pouvez choisir l'option 'micro', 'macro', ou 'weighted'
    f1_scores.append(f1)


# Tracer le graphique avec les scores F1
plt.figure(figsize=(12, 6))
plt.plot(range(1, 40), f1_scores, color='green', linestyle='dashed', marker='o', markerfacecolor='orange', markersize=10)
plt.title('Score F1 pour les différentes valeurs de k')
plt.xlabel('K')
plt.ylabel('Score F1')


#Interpretation
#Le meilleur nombre de voisins k=38 ou bien 39
knn = KNeighborsClassifier(39)
knn_model = knn.fit(X_train, y_train)
y_pred_knn =knn_model.predict(X_test)

# print('Accuracy of K-NN classifier on training set: {:.2f}'
#   .format(knn.score(X_train, y_train)))   !!!!!!!!
print("Accuracy of K-NN classifier on test set: {:.2f}".format(knn.score(X_test, y_test)))
print(confusion_matrix(y_test, y_pred_knn))
print(classification_report(y_test, y_pred_knn))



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



# Appliquer Decision Tree
clf=DecisionTreeClassifier(random_state=0)
clf=clf.fit(X_train, y_train)
y_pred=clf.predict(X_test)

print("Matrice de confusion: ")
print(confusion_matrix(y_test, y_pred))

# clf tree
print("CLF: ")
print(tree.plot_tree(clf))


# claf1 tree
claf1=DecisionTreeClassifier( max_depth=4,random_state=0)
claf1=claf1.fit(X_train, y_train)
y_predDT1=claf1.predict(X_test)

print("CLAF1: ")
print(tree.plot_tree(claf1))


# Comparaison
fpr, tpr , threshold= roc_curve(y_test, y_pred_knn)
roc_auc = auc(fpr, tpr)

fpr1, tpr1, threshold1 = roc_curve(y_test, y_pred_svc_1)
roc_auc1 = auc(fpr1, tpr1)

fpr2, tpr2, threshold2 = roc_curve(y_test, y_pred_svc_2)
roc_auc2 = auc(fpr2, tpr2)

fpr3, tpr3, threshold3 = roc_curve(y_test, y_pred_svc_3)
roc_auc3 = auc(fpr3, tpr3)

fpr4, tpr4, threshold4 = roc_curve(y_test, y_pred_svc_4)
roc_auc4 = auc(fpr4, tpr4)

fpr5, tpr5, threshold5 = roc_curve(y_test, y_pred)
roc_auc5 = auc(fpr5, tpr5)


# Configuration plt
plt.figure(figsize=(15,8))
plt.plot(fpr, tpr, color='navy', lw=2, label='KNN ROC curve (area = %0.2f)'% roc_auc)
plt.plot(fpr1, tpr1, color='yellow', lw=2, label='SVM5RBF) ROC curve (area = %0.2f)'% roc_auc1)
plt.plot(fpr2, tpr2, color='green', lw=2, label='SVM(poly) ROC curve (area = %0.2f)'% roc_auc2)
plt.plot(fpr3, tpr3, color='blue', lw=2, label='SVM (linear) ROC curve (area = %0.2f)'% roc_auc3)
plt.plot(fpr4, tpr4, color='black', lw=2, label='SVM (sigmoid) ROC curve (area = %0.2f)'% roc_auc4)
plt.plot(fpr5, tpr5, color='cyan', lw=2, label='Decision Tree ROC curve (area = %0.2f)'% roc_auc5)

plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Spécificité: False Positive Rate')
plt.ylabel('Sensibilité: True Positive Rate')
plt.title('Classifiers ROC curves')
plt.legend(loc = "lower right")


plt.show()
