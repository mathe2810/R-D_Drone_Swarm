# 📚 Commandes Anaconda - Mémo Rapide

## ℹ️ Ton Environnement Actuel

```
🏗️ Installation:  Miniconda3
📁 Chemin:        C:\Users\mathe\miniconda3
🐍 Env Python:    myenv (Anaconda env nommé)
💾 Alternative:   .venv (virtual env classique)
```

---

## 🚀 Commandes Essentielles

### 1️⃣ **Lister les environnements disponibles**
```bash
conda env list
```
📌 Affiche tous tes environnements (le `*` indique l'actif)

---

### 2️⃣ **Activer un environnement**

#### Option A: Avec Anaconda (myenv)
```bash
conda activate myenv
```

#### Option B: Avec venv classique
```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Windows CMD
.venv\Scripts\activate.bat

# Mac/Linux
source .venv/bin/activate
```

---

### 3️⃣ **Créer un nouvel environnement**

#### Avec Anaconda
```bash
# Créer un env vide
conda create -n mon_env python=3.12

# Créer avec paquets spécifiques
conda create -n mon_env python=3.12 numpy pandas matplotlib
```

#### Avec venv
```bash
python -m venv mon_env
```

---

### 4️⃣ **Installer des paquets**

#### Avec Anaconda (recommandé)
```bash
# Dans l'env myenv activé
conda install numpy matplotlib scikit-learn

# Installer depuis un fichier requirements.txt
conda install --file requirements.txt

# Version spécifique
conda install numpy=2.0.0
```

#### Avec pip
```bash
pip install numpy matplotlib
pip install -r requirements.txt
```

---

### 5️⃣ **Lister les paquets installés**
```bash
# Voir TOUS les paquets
conda list

# Voir la version Python
python --version

# Vérifier un paquet spécifique
conda list | grep numpy
```

---

### 6️⃣ **Désactiver/Quitter l'environnement**
```bash
conda deactivate
```

---

### 7️⃣ **Supprimer un environnement**
```bash
conda remove -n myenv --all
```

---

## 📦 Importer/Exporter un Environnement

### Exporter ton env (myenv)
```bash
# Pour partager avec d'autres
conda env export > environment.yml

# Syntaxe légère (moins de dépendances)
conda env export --no-builds > environment.yml
```

### Importer un env depuis un fichier
```bash
conda env create -f environment.yml
```

---

## 🔍 Commandes Avancées

### Chercher un paquet disponible
```bash
conda search numpy
```

### Mettre à jour un paquet
```bash
conda update numpy

# Mettre à jour Anaconda
conda update conda

# Mettre à jour tous les paquets
conda update --all
```

### Supprimer un paquet
```bash
conda remove numpy
```

### Créer un env depuis un Python spécifique
```bash
# Utiliser une version Python précise
conda create -n mon_env python=3.9 numpy matplotlib
```

---

## 🐍 Tes Environnements Python Disponibles

```
✅ C:\Users\mathe\miniconda3\python.exe          (Python de base Miniconda)
✅ C:\Users\mathe\miniconda3\envs\myenv\python.exe (Ton env Anaconda 'myenv')
✅ C:\Users\mathe\OneDrive\Documents\AirSim_Scripts\.venv\Scripts\python.exe (venv local)
✅ C:\Users\mathe\AppData\Local\Programs\Python\Python312\python.exe (Python 3.12)
✅ C:\Users\mathe\AppData\Local\Programs\Python\Python39\python.exe (Python 3.9)
```

---

## 💡 Tips & Astuces

### 1. Vérifier quel env est actif
```bash
# Affiche le chemin de Python actif
python -c "import sys; print(sys.executable)"
```

### 2. Créer un alias rapide (Windows PowerShell)
```powershell
# Ajouter à ton $PROFILE PowerShell
function activate-myenv { conda activate myenv }
function deactivate-env { conda deactivate }

# Puis tu peux faire:
activate-myenv
```

### 3. Vérifier l'espace disque de Conda
```bash
conda clean --all --dry-run  # Voir ce qui sera supprimé
conda clean --all             # Nettoyer les anciens paquets
```

### 4. Supprimer le cache pip
```bash
pip cache purge
```

---

## 🎯 Commandes Fréquentes pour TES PROJETS

```bash
# 1. Activer myenv
conda activate myenv

# 2. Installer les dépendances AirSim
pip install airsim numpy matplotlib

# 3. Lancer un script
python drone_forward_planner.py

# 4. Quitter
conda deactivate
```

---

## ⚠️ Troubleshooting

### "conda: command not found"
```bash
# Ajouter Conda au PATH (Windows)
# Ou réinstaller Miniconda en cochant "Add miniconda to PATH"
```

### Switching rapidement entre envs
```bash
# De myenv à Python 3.9
conda deactivate
python39

# Ou directement:
C:\Users\mathe\AppData\Local\Programs\Python\Python39\python.exe script.py
```

### Vérifier la compatibilité
```bash
conda list --export > requirements.txt
```

---

## 📌 Résumé RAPIDE (pour TOI!)

| Action | Commande |
|--------|----------|
| **Lister envs** | `conda env list` |
| **Activer myenv** | `conda activate myenv` |
| **Installer paquet** | `conda install numpy` |
| **Voir paquets** | `conda list` |
| **Désactiver** | `conda deactivate` |
| **Créer env** | `conda create -n new python=3.12` |
| **Supprimer env** | `conda remove -n old --all` |
| **Exporter env** | `conda env export > env.yml` |
| **Importer env** | `conda env create -f env.yml` |

---

**Dernière mise à jour**: 10 Février 2026
