# KNN

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score, confusion_matrix, classification_report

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
plt.show()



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
y_test.shape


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
plt.show()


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
