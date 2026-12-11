# Implémentation d'un Perceptron Multicouche (MLP) en Python

Ce dépôt présente la conception, l'implémentation *from scratch* et l'évaluation d'un **réseau de neurones artificiels de type Perceptron Multicouche (MLP)** en Python pour une tâche de classification binaire à partir d'un jeu de données tabulaires (`BDD_MLP1.csv`).

---

## Objectifs du projet

* **Traitement et fiabilisation des données :** Chargement d'un fichier CSV brut, nettoyage des anomalies syntaxiques, contrôle d'intégrité et normalisation des variables explicatives.
* **Compréhension algorithmique approfondie :** Implémentation complète des mécanismes mathématiques d'un réseau de neurones sans recours aux frameworks de Deep Learning haut niveau (comme TensorFlow ou PyTorch).
* **Évaluation rigoureuse :** Validation des performances sur un jeu de test indépendant en évitant toute fuite de données (*data leakage*).

---

## Structure et méthodologie

### 1. Préparation et audit des données (`BDD_MLP1.csv`)
* **Volume :** 1 372 observations.
* **Nettoyage & Typage :** Suppression des caractères parasites, conversion stricte des colonnes en types numériques et vérification de l'absence de valeurs manquantes (`NaN`).
* **Analyse exploratoire :** Étude statistique descriptive et vérification de l'équilibre des classes cibles.
* **Prétraitement :** Séparation en ensembles d'entraînement et de test, suivie d'une standardisation (`StandardScaler` de `Scikit-learn`) ajustée uniquement sur les données d'entraînement.

### 2. Architecture du Perceptron Multicouche (MLP)
Le modèle est codé intégralement avec **NumPy** autour des étapes suivantes :
* **Initialisation des paramètres :** Génération des matrices de poids ($W$) et des vecteurs de biais ($b$).
* **Propagation avant (*Forward Propagation*) :** Calcul des combinaisons linéaires et application des fonctions d'activation (Sigmoïde / ReLU selon les couches).
* **Fonction de coût :** Calcul de l'entropie croisée binaire (*Binary Cross-Entropy* — BCE) pour mesurer l'écart entre les prédictions et les valeurs réelles.
* **Rétropropagation du gradient (*Backpropagation*) :** Calcul analytique des dérivées partielles et mise à jour des poids par descente de gradient sur **5 000 itérations**.

### 3. Visualisation et évaluation
* Suivi de la courbe de convergence de la fonction de coût au fil des itérations avec **Matplotlib**.
* Calcul des métriques de classification (précision globale / *accuracy*) sur les données d'entraînement et de test.

---

## Technologies utilisées

* **Langage :** Python 3
* **Manipulation de données :** `Pandas`, `NumPy`
* **Prétraitement & Évaluation :** `Scikit-learn`
* **Visualisation :** `Matplotlib`
* **Environnement :** Jupyter Notebook

---

## Installation et exécution

1. **Cloner le dépôt :**
   ```bash
   git clone https://github.com/Celyanee/projet-mlp-python.git
   cd projet-mlp-python
   ```

2. **Installer les dépendances :**
   ```bash
   pip install numpy pandas scikit-learn matplotlib jupyter
   ```

3. **Lancer le notebook :**
   Assurez-vous que le fichier `BDD_MLP1.csv` se trouve à la racine du répertoire, puis exécutez :
   ```bash
   jupyter notebook
   ```

---

## Auteur

**Yanis Iguenane**  
Étudiant en Licence 3 Informatique — Université Paris 8  
[GitHub](https://github.com/Celyanee)