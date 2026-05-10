# Neural Network from Scratch — MNIST Digit Recognizer

Implémentation d'un réseau de neurones à deux couches **from scratch** avec NumPy, appliqué à la reconnaissance de chiffres manuscrits (dataset MNIST / Kaggle).

> Aucun framework de deep learning (TensorFlow, PyTorch…) n'est utilisé. Toutes les opérations (propagation avant, rétropropagation, descente de gradient) sont codées à la main en NumPy.

---

## Architecture du réseau

```
Entrée x ∈ ℝ^784  →  [Couche cachée : 10 neurones, ReLU]  →  [Sortie : 10 neurones, Softmax]
```

| Couche | Taille | Activation |
|--------|--------|------------|
| Entrée $a^{[0]}$ | 784 (= 28 × 28 pixels) | — |
| Cachée $a^{[1]}$ | 10 | ReLU |
| Sortie $a^{[2]}$ | 10 (une par chiffre 0–9) | Softmax |

---

## Mathématiques

### Propagation avant

$$Z^{[1]} = W^{[1]}X + b^{[1]}, \quad A^{[1]} = \text{ReLU}(Z^{[1]})$$

$$Z^{[2]} = W^{[2]}A^{[1]} + b^{[2]}, \quad A^{[2]} = \text{Softmax}(Z^{[2]})$$

### Rétropropagation

$$dZ^{[2]} = A^{[2]} - Y$$

$$dW^{[2]} = \frac{1}{m} dZ^{[2]} {A^{[1]}}^T, \quad db^{[2]} = \frac{1}{m}\sum dZ^{[2]}$$

$$dZ^{[1]} = {W^{[2]}}^T dZ^{[2]} \cdot \text{ReLU}'(Z^{[1]})$$

$$dW^{[1]} = \frac{1}{m} dZ^{[1]} X^T, \quad db^{[1]} = \frac{1}{m}\sum dZ^{[1]}$$

---

## Dataset

- **Source** : [Kaggle — Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer)
- **Format** : CSV, images 28 × 28 pixels en niveaux de gris (0–255)
- **Split** :
  - Validation (`dev`) : 1 000 exemples
  - Entraînement (`train`) : le reste (~41 000 exemples)
- **Prétraitement** : normalisation des pixels dans $[0, 1]$ (division par 255)

---

## Résultats

| Ensemble | Précision |
|----------|-----------|
| Validation (dev) | **81,4 %** |

Exemples de prédictions :

| Image | Label réel | Prédiction |
|-------|-----------|------------|
| 7 | 7 | ✅ 7 |
| 3 | 3 | ✅ 3 |
| 6 | 6 | ❌ 4 |
| 7 | 7 | ✅ 7 |

---

## Structure du projet

```
.
├── nn_base.ipynb        # Notebook principal
├── nn_base.html         # Export HTML du notebook
├── nn_base.tex          # Export LaTeX du notebook
├── output_9_1.png       # Exemple de prédiction (7)
├── output_9_3.png       # Exemple de prédiction (3)
├── output_9_5.png       # Exemple de prédiction (6, mal classé)
├── output_9_7.png       # Exemple de prédiction (7)
└── README.md
```

---

## Dépendances

```bash
pip install numpy pandas matplotlib
```

| Bibliothèque | Usage |
|---|---|
| `numpy` | Calcul matriciel, propagation, gradients |
| `pandas` | Chargement du CSV |
| `matplotlib` | Visualisation des images |

---

## Lancer le notebook

```bash
jupyter notebook nn_base.ipynb
```

Adapter le chemin du fichier CSV dans la cellule de chargement :

```python
data = pd.read_csv('chemin/vers/train.csv')
```

---

## Pistes d'amélioration

- Augmenter la taille de la couche cachée (ex. 128 ou 256 neurones)
- Ajouter plusieurs couches cachées
- Utiliser une fonction de coût cross-entropique explicite
- Implémenter un mini-batch gradient descent
- Ajouter du dropout ou de la régularisation L2
