import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import MinMaxScaler
from sklearn import tree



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


plt.show()
