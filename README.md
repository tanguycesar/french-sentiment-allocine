# Analyse de sentiment sur les avis de films français (Allociné)

Classification binaire (avis **positif** / **négatif**) de critiques de films en
français, du modèle de référence interprétable jusqu'à un ensemble calibré,
avec une évaluation statistiquement rigoureuse (intervalles de confiance
bootstrap et test de McNemar).

> **TL;DR** — Ensemble final : **93,7 % d'exactitude** et **0,983 d'AUC** sur
> 20 000 avis de test jamais vus. Pipeline scikit-learn 100 % reproductible,
> testé (`pytest`), avec analyse d'interprétabilité et d'erreurs.

![Comparaison des modèles](results/figures/model_comparison.png)

---

## Pourquoi ce projet

Le sentiment en français est un bon banc d'essai : la **négation** ("pas
terrible", "sans intérêt") inverse le sens sans changer les mots, ce qui piège
les modèles naïfs. L'objectif est de montrer une démarche de data scientist
complète et honnête :

- partir d'un **modèle simple et interprétable** avant de complexifier ;
- **quantifier l'incertitude** au lieu d'annoncer un seul chiffre ;
- **tester la significativité** des écarts entre modèles ;
- **regarder les erreurs** pour comprendre les limites.

## Données

[Dataset Allociné](https://huggingface.co/datasets/tblard/allocine) (Théophile
Blard, 2019) : 200 000 avis récupérés sur allocine.fr, étiquetés à partir de la
note en étoiles (≤ 2★ → négatif, ≥ 4★ → positif).

| Split | Avis | % positifs | Longueur moyenne |
|-------|-----:|-----------:|-----------------:|
| Train | 160 000 | 50,4 % | ~542 caractères |
| Validation | 20 000 | 49,0 % | ~549 caractères |
| Test | 20 000 | 48,0 % | ~549 caractères |

Les classes sont équilibrées : l'**exactitude** est donc une métrique honnête.
Les résultats ci-dessous utilisent un sous-échantillon d'entraînement stratifié
de **40 000 avis** (voir [Reproduction](#reproduction) ; `--sample` contrôle la
taille).

## Approche

```
avis brut ──► nettoyage léger ──► TF-IDF (1,2)-grammes ──► classifieur ──► sentiment
             (URL/HTML, unicode)   uni + bigrammes         NB / LogReg / SVM
```

Choix clés et justification :

- **TF-IDF mots avec bigrammes `(1,2)`.** Les bigrammes capturent la négation
  ("pas bon", "sans intérêt") qu'un modèle unigramme lit à l'envers.
- **Pas de suppression de stop-words ni de racinisation.** En français, "pas",
  "ne", "sans" *portent* le sentiment ; les retirer dégrade le modèle.
- **`sublinear_tf`** pour amortir l'effet des mots très répétés dans les longs avis.
- **Modèle final = ensemble à vote souple** de trois apprenants qui partagent la
  même représentation mais font des erreurs différentes.

## Résultats

Évaluation sur les **20 000 avis de test** (jamais vus). Intervalles de
confiance à 95 % par **bootstrap** (1 000 rééchantillonnages).

| Modèle | Exactitude | IC 95 % | F1 (macro) | ROC-AUC |
|--------|-----------:|:-------:|-----------:|--------:|
| Naive Bayes | 0,922 | [0,918 – 0,926] | 0,922 | 0,976 |
| Régression logistique | 0,935 | [0,932 – 0,938] | 0,935 | 0,983 |
| SVM linéaire (calibré) | 0,935 | [0,932 – 0,939] | 0,935 | 0,983 |
| **Ensemble (vote souple)** | **0,937** | **[0,933 – 0,940]** | **0,936** | **0,983** |

<p align="center">
  <img src="results/figures/confusion_matrix.png" width="45%" />
  <img src="results/figures/roc_curves.png" width="52%" />
</p>

**L'écart est-il réel ?** Un **test de McNemar** entre l'ensemble et le meilleur
modèle unique donne *p* ≈ 0,06 : l'ensemble gagne quelques avis (134 corrigés
contre 104 perdus) mais l'amélioration n'est **pas significative** au seuil de
5 %. Autrement dit, une régression logistique seule est déjà quasi optimale
pour cette tâche — un résultat utile à connaître avant de déployer quelque
chose de plus lourd.

## Interprétabilité

Les poids de la régression logistique se lisent directement. Les mots les plus
discriminants sont exactement ceux qu'on attend, ce qui donne confiance dans le
modèle :

![Features les plus importantes](results/figures/top_features.png)

- **Vers le positif** : *excellent, magnifique, superbe, très bon, adore, parfait*
- **Vers le négatif** : *ennuyeux, mauvais, navet, nul, déception, **pas***

La présence de **« pas »** parmi les indices négatifs confirme le choix de
conserver les mots de négation.

## Analyse d'erreurs

L'ensemble se trompe sur **6,4 %** des avis. En inspectant les erreurs les plus
« confiantes » (`results/error_analysis.json`), on retrouve des cas
intrinsèquement difficiles : avis **ironiques ou sarcastiques**, critiques
**mitigées** qui listent du positif *et* du négatif, et avis dont la note en
étoiles colle mal au texte (bruit d'étiquetage). Ce sont les limites attendues
d'un modèle sac-de-mots, et la piste naturelle vers un modèle contextuel
(CamemBERT).

## Reproduction

```bash
# 1. installer
pip install -r requirements.txt

# 2. télécharger le dataset (~65 Mo, depuis le Hugging Face Hub)
python -m src.data

# 3. entraîner + évaluer (reproduit le tableau ci-dessus)
python -m src.train --sample 40000

# 4. tester une phrase
python -m src.predict "Un chef-d'oeuvre, j'ai adore du debut a la fin."
python -m src.predict "Scenario creux et jeu d'acteurs catastrophique."

# 5. lancer les tests unitaires
pytest -q
```

Tout est déterministe (`random_state=42`).

## Structure du dépôt

```
allocine-sentiment/
├── src/
│   ├── data.py         # téléchargement + chargement des splits
│   ├── preprocess.py   # nettoyage léger du texte
│   ├── models.py       # pipelines TF-IDF + NB / LogReg / SVM + ensemble
│   ├── train.py        # entraînement + évaluation (point d'entrée)
│   ├── evaluate.py     # métriques, IC bootstrap, test de McNemar
│   └── predict.py      # inférence sur du texte nouveau
├── tests/              # tests unitaires (pytest)
├── notebooks/          # exploration & narration des résultats
├── results/            # métriques (JSON) + figures (PNG)
├── requirements.txt
└── Makefile
```

## Limites & pistes

- **Sac-de-mots** : pas de compréhension du contexte long ni de l'ironie.
  Suite logique : fine-tuning de **CamemBERT** (BERT français), qui dépasse
  généralement 95 % sur ce jeu de données.
- **Domaine** : entraîné sur des avis de films ; se généralise mal tel quel à
  d'autres domaines (produits, restauration).
- **Étiquetage** : les labels dérivent des étoiles, imparfaitement corrélées au
  texte — une part irréductible du taux d'erreur.

## Stack technique

Python · scikit-learn · pandas · NumPy · SciPy · Matplotlib · pytest

## Licence

MIT — voir [LICENSE](LICENSE).

---

*Données : dataset Allociné de Théophile Blard, sous licence MIT.*
