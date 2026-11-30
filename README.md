# Prédiction de l'accouchement prématuré : KNN, SVM et Arbre de décision

Atelier d'apprentissage supervisé visant à aider les gynécologues à identifier les facteurs de risque d'accouchement prématuré et à prédire si une future maman aura besoin d'un accouchement prématuré.

## Jeu de données

Le fichier `Accouchement.xls` contient **390 patientes** (déjà en travail prématuré) décrites par 13 variables prénatales, plus la variable cible `PREMATURE` (`positif` / `negatif`).

**Déséquilibre des classes** : 266 `positif` contre 124 `negatif` → dataset biaisé, à prendre en compte dans l'interprétation des métriques.

## Méthodologie

1. **Exploration** : `head`, `tail`, `shape`, répartition des classes (`countplot` Seaborn).
2. **Préparation** :
   - Encodage de la cible avec `pd.factorize` (`positif` = 0, `negatif` = 1).
   - Séparation train/test avec `train_test_split(random_state=10)` (292 / 98 échantillons).
   - Normalisation avec `MinMaxScaler`, formule (x - xmin) / (xmax - xmin).
3. **Modèles testés** :
   - **KNN** : choix du meilleur `k` via le score F1 pondéré pour k de 1 à 39 (k = 39 retenu).
   - **SVM** avec 4 noyaux : RBF, polynomial, linéaire, sigmoïde.
   - **Arbre de décision** : arbre complet et arbre limité à `max_depth=4`.
4. **Évaluation** : matrice de confusion, `classification_report`, courbes ROC et AUC comparées.

## Résultats (jeu de test, 98 échantillons)

| Modèle | Accuracy |
|--------|----------|
| KNN (k = 39) | 0.69 |
| SVM (RBF) | 0.65 |
| SVM (poly) | 0.71 |
| SVM (linéaire) | 0.66 |
| SVM (sigmoïde) | 0.61 |
| Arbre de décision | 0.62 |

Le SVM à noyau polynomial obtient la meilleure accuracy, suivi du KNN.


## Installation et exécution

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xlrd
jupyter notebook Notebook_classification_Correction.ipynb
```

Placer `Accouchement.xls` dans le même dossier que le notebook.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn.
