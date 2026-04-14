# 🏦 Système d'Évaluation de Prêt Bancaire

> **Projet Data Mining — Master IPS, S1 | Faculté des Sciences de Rabat**

Application web de prédiction d'éligibilité au crédit bancaire utilisant un modèle de **Régression Logistique** entraîné sur un jeu de données réel de demandes de prêts.

---

## 📋 Table des matières

- [Description du projet](#-description-du-projet)
- [Architecture du projet](#-architecture-du-projet)
- [Dataset](#-dataset)
- [Modèle de Machine Learning](#-modèle-de-machine-learning)
- [Installation et exécution](#-installation-et-exécution)
- [Utilisation](#-utilisation)
- [Les deux versions de l'application](#-les-deux-versions-de-lapplication)
- [Stack technique](#-stack-technique)
- [Structure des fichiers](#-structure-des-fichiers)

---

## 📖 Description du projet

Ce projet est une application complète de **Data Mining** qui couvre tout le pipeline classique :

1. **Exploration et analyse des données (EDA)** — dans le notebook Jupyter
2. **Prétraitement des données** — gestion des valeurs manquantes, encodage des variables catégorielles
3. **Entraînement d'un modèle de classification** — Régression Logistique via scikit-learn
4. **Déploiement sous forme d'application web** — API Flask + interface HTML/CSS/JS

L'objectif est de prédire si un demandeur de prêt bancaire sera **approuvé** ou **refusé**, en se basant sur ses informations personnelles et financières.

---

## 🏗 Architecture du projet

```
┌─────────────────────────────────────────────────┐
│                  Navigateur Web                 │
│         (Interface utilisateur HTML/JS)         │
└──────────────────────┬──────────────────────────┘
                       │  POST /predict (JSON)
                       ▼
┌─────────────────────────────────────────────────┐
│               Serveur Flask (Python)            │
│  ┌───────────────────────────────────────────┐  │
│  │  1. Réception des données du formulaire   │  │
│  │  2. Encodage des variables catégorielles  │  │
│  │     via LabelEncoders sauvegardés         │  │
│  │  3. Construction du vecteur de features   │  │
│  │  4. Prédiction via le modèle chargé       │  │
│  │  5. Renvoi du résultat + probabilités     │  │
│  └───────────────────────────────────────────┘  │
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────┐
│          loan_model.joblib (modèle sérialisé)   │
│  • Modèle LogisticRegression (scikit-learn)     │
│  • LabelEncoders pour les variables catégorielles│
│  • Liste ordonnée des feature columns           │
└─────────────────────────────────────────────────┘
```

---

## 📊 Dataset

Le fichier **`Bank.csv`** contient **615 enregistrements** de demandes de prêts avec les colonnes suivantes :

| Colonne              | Type          | Description                                       |
|----------------------|---------------|---------------------------------------------------|
| `Loan_ID`            | Identifiant   | Identifiant unique du prêt                        |
| `Gender`             | Catégorielle  | Genre (`Male` / `Female`)                         |
| `Married`            | Catégorielle  | Situation matrimoniale (`Yes` / `No`)             |
| `Dependents`         | Catégorielle  | Nombre de personnes à charge (`0`, `1`, `2`, `3+`)|
| `Education`          | Catégorielle  | Niveau d'éducation (`Graduate` / `Not Graduate`)  |
| `Self_Employed`      | Catégorielle  | Travailleur indépendant (`Yes` / `No`)            |
| `ApplicantIncome`    | Numérique     | Revenu mensuel du demandeur                       |
| `CoapplicantIncome`  | Numérique     | Revenu mensuel du co-demandeur                    |
| `LoanAmount`         | Numérique     | Montant du prêt demandé (en milliers)             |
| `Loan_Amount_Term`   | Numérique     | Durée du prêt (en mois)                           |
| `Credit_History`     | Binaire       | Historique de crédit (`1` = bon, `0` = mauvais)   |
| `Property_Area`      | Catégorielle  | Zone du bien (`Urban` / `Semiurban` / `Rural`)    |
| `Loan_Status`        | Cible (Target)| Statut du prêt (`Y` = approuvé, `N` = refusé)    |

> ⚠️ Le dataset contient des **valeurs manquantes** dans plusieurs colonnes — le traitement de ces valeurs est effectué dans le notebook.

---

## 🤖 Modèle de Machine Learning

- **Algorithme** : Régression Logistique (`LogisticRegression` de scikit-learn)
- **Accuracy obtenue** : **~78.9%**
- **Variables utilisées (features)** :
  - `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed` (catégorielles → encodées via `LabelEncoder`)
  - `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History` (numériques)
  - `Property_Area` (catégorielle → encodée)

Le modèle est sauvegardé dans **`loan_model.joblib`** qui contient :
- L'objet modèle entraîné
- Les `LabelEncoder` pour chaque variable catégorielle (pour transformer les entrées utilisateur)
- La liste ordonnée des colonnes de features

L'analyse exploratoire complète (visualisations, corrélations, gestion des valeurs manquantes, entraînement et évaluation du modèle) se trouve dans le notebook **`mini_projet_datamining.ipynb`**.

---

## ⚙️ Installation et exécution

### Prérequis

- **Python 3.8+** installé sur ta machine
- **pip** (gestionnaire de paquets Python)

### 1. Cloner / copier le projet

Place tous les fichiers du projet dans un même dossier.

### 2. Installer les dépendances

```bash
pip install flask joblib numpy scikit-learn
```

> 💡 Si tu veux aussi exécuter le notebook Jupyter, installe en plus :
> ```bash
> pip install jupyter pandas matplotlib seaborn
> ```

### 3. Lancer l'application

#### Version complète (avec historique de crédit) :
```bash
python app.py
```
➡️ L'application sera accessible sur **http://localhost:5000**

#### Version sans historique de crédit :
```bash
python app_no_credit.py
```
➡️ L'application sera accessible sur **http://localhost:5001**

---

## 🖥 Utilisation

1. Ouvre ton navigateur et va sur `http://localhost:5000` (ou `5001`)
2. Remplis le formulaire avec les informations du demandeur :
   - **Informations personnelles** : genre, situation matrimoniale, personnes à charge, éducation, statut d'emploi, zone du bien
   - **Informations financières** : revenus, montant du prêt, durée, historique de crédit
3. Clique sur **« Évaluer l'éligibilité »**
4. Le résultat s'affiche avec :
   - ✅ **PRÊT APPROUVÉ** ou ❌ **PRÊT REFUSÉ**
   - La **probabilité d'approbation** (en %)
   - La **probabilité de refus** (en %)
5. Clique sur **« Nouvelle évaluation »** pour recommencer

---

## 🔀 Les deux versions de l'application

| | `app.py` (port 5000) | `app_no_credit.py` (port 5001) |
|---|---|---|
| **Template** | `index.html` | `index_no_credit.html` |
| **Historique de crédit** | ✅ Demandé à l'utilisateur | ❌ Non demandé (fixé à `1` par défaut) |
| **Cas d'usage** | Évaluation complète | Quand l'info de crédit n'est pas disponible |
| **Port** | 5000 | 5001 |

La version **`app_no_credit.py`** est utile lorsqu'on ne dispose pas de l'historique de crédit du demandeur. Dans ce cas, la valeur est automatiquement fixée à `1` (bon historique) côté serveur.

---

## 🛠 Stack technique

| Composant | Technologie |
|---|---|
| **Backend** | Python 3, Flask |
| **Frontend** | HTML5, CSS3 (design moderne avec glassmorphism), JavaScript (Fetch API) |
| **Machine Learning** | scikit-learn (LogisticRegression, LabelEncoder) |
| **Sérialisation du modèle** | joblib |
| **Calcul numérique** | NumPy |
| **Analyse de données** | Jupyter Notebook, pandas, matplotlib, seaborn |
| **Police** | Google Fonts (Inter) |

---

## 📁 Structure des fichiers

```
Projet/
├── Bank.csv                          # Dataset des demandes de prêt (615 lignes)
├── mini_projet_datamining.ipynb      # Notebook Jupyter : EDA + entraînement du modèle
├── loan_model.joblib                 # Modèle sérialisé (modèle + encoders + features)
├── app.py                            # Serveur Flask — version complète (port 5000)
├── app_no_credit.py                  # Serveur Flask — version sans crédit (port 5001)
├── templates/
│   ├── index.html                    # Interface web — version complète
│   └── index_no_credit.html          # Interface web — version sans historique de crédit
└── README.md                         # Ce fichier
```

---

## 📝 Notes

- Le modèle a été entraîné offline dans le notebook puis exporté via `joblib`. Il est chargé au démarrage du serveur Flask.
- L'interface est **responsive** (s'adapte aux écrans mobiles).
- La communication frontend ↔ backend se fait via l'**API REST** (`POST /predict`) avec des données JSON.
- Les résultats incluent les **probabilités** de chaque classe grâce à `model.predict_proba()`.

---

*Projet réalisé dans le cadre du module Data Mining — Master IPS, S1, FSR.*
