# Rapport de projet — Trading algorithmique par apprentissage par renforcement

## Résumé

Ce projet étudie l'utilisation d'agents de Reinforcement Learning (RL) pour choisir une exposition à un actif financier à chaque heure. Le critère de l'environnement est la valeur finale du portefeuille, avec un capital initial de 1 000 $ et des frais de transaction.

Les principales expériences comparent DQN et QRDQN sur neuf historiques. La correction du prétraitement et le passage à QRDQN améliorent plusieurs indicateurs, mais les résultats restent très dépendants des actifs et des périodes historiques. Les évaluations sont **in-sample** : les mêmes historiques complets servent à l'entraînement et à l'évaluation. Elles ne démontrent donc pas une capacité de généralisation hors échantillon.

Le meilleur compromis documenté en matière de risque est QRDQN V4, sans levier et avec une pénalité de rotation de 0,03 : valeur finale moyenne rapportée de **19 138,55 $**, cinq actifs battus sur neuf et aucune liquidation. Cette moyenne reste largement tirée par DOGEEUR. En score brut, DQN V2 affiche une moyenne supérieure (**161 637,13 $**), mais ce résultat est dominé par sa valeur de **1 366 606,83 $** sur DOGEEUR et ne représente pas une performance équilibrée.

## 1. Problème et environnement

L'agent choisit la proportion du portefeuille investie dans l'actif, le reste étant détenu en liquidités. L'environnement fourni est `gym-trading-env-continuous` et le critère de performance demandé est la valorisation finale du portefeuille (`portfolio_valuation`).

| Paramètre | Valeur |
|---|---:|
| Capital initial | 1 000 $ |
| Pas de temps | 1 heure |
| Frais de transaction | 0,1 % |
| Intérêt d'emprunt | 0,02 % par jour, soit 0,02 % / 24 par heure |
| Épisodes principaux | Historiques complets, sans fenêtrage |
| Données | 9 historiques horaires : 3 cryptomonnaies Binance et 6 actifs yfinance |

Les historiques sont parcourus en entier. Il n'y a pas de séparation entraînement/test dans les expériences rapportées ; les évaluations par actif sont donc in-sample.

## 2. Méthode

### 2.1 État et prétraitement

Les expériences DQN V1/V2 et QRDQN V2/V3/V4 utilisent les cinq variables de marché produites par `preprocess_qrdqn.py`, ainsi que deux variables décrivant le portefeuille :

- `feature_z_ret_24` : rendement logarithmique sur 24 heures normalisé par la volatilité ;
- `feature_z_ret_168` : rendement logarithmique sur 168 heures normalisé par la volatilité correspondante ;
- `feature_trend_regime` : indicateur de régime fondé sur les EMA 48 h et 336 h ;
- `feature_rsi_24` : RSI centré ;
- `feature_vol_ratio` : ratio de volatilité courte sur volatilité moyenne ;
- `position` et `real_position` : état de la position du portefeuille.

Une première version du prétraitement normalisait incorrectement le rendement à 168 h avec une volatilité courte. Cette erreur a été corrigée dans `preprocess_qrdqn.py` avant DQN V2 et les expériences suivantes.

Un essai préliminaire séparé utilisait neuf features brutes, trois niveaux d'action et un batch de 64. Ses résumés disponibles indiquent des moyennes différentes (3 625,49 $ contre 3 194,98 $ pour Buy & Hold, et 1 210,45 $ contre 1 098,01 $). Faute de résultats par actif et de protocole suffisamment concordants, cet essai n'est pas fusionné avec les comparaisons principales.

### 2.2 Actions et coûts

La grille d'action principale est `[0.0, 0.5, 1.0, 1.5]` : liquidités, expositions partielles ou complètes, et levier. QRDQN V4 retire l'action `1.5` et utilise `[0.0, 0.5, 1.0]` afin d'éliminer le levier.

Les frais de transaction sont prélevés par l'environnement. Les expériences ajoutent aussi une pénalité de changement de position à la récompense :

```text
r_t = 100 × ln(V_t / V_(t-1)) - λ × |position_t - position_(t-1)|
```

où `V_t` est la valeur du portefeuille et `λ` varie selon l'expérience.

### 2.3 Algorithmes et hyperparamètres

- **DQN** estime une valeur Q scalaire pour chaque action.
- **QRDQN** apprend une représentation en quantiles de la distribution des retours futurs (50 quantiles dans les principaux essais). En l'absence d'une règle de décision explicitement sensible au risque, la modélisation distributionnelle ne garantit pas à elle seule une politique plus prudente ni des drawdowns plus faibles.

Configuration commune aux principales expériences : `MlpPolicy [128, 128]`, replay buffer de 300 000 transitions, batch de 256, learning rate `1e-4`, `target_update_interval=2 000`, exploration epsilon de 1,0 à 0,02 sur les 25 % premiers timesteps, seed 42 et budget généralement fixé à 800 000 timesteps.

## 3. Résultats comparatifs

Les valeurs ci-dessous sont les résumés d'évaluations déterministes par actif communiqués pour les expériences principales. Les moyennes peuvent être dominées par un seul actif ; les taux de victoire, médianes et résultats hors DOGEEUR permettent de nuancer leur interprétation.

| Expérience | Moyenne finale rapportée | Médiane | Actifs battant Buy & Hold | Changements de position | Lecture principale |
|---|---:|---:|---:|---:|---|
| Buy & Hold | 3 330,85 $ | 1 379,14 $ | — | 0 | Référence passive |
| DQN V1 (`λ=0,005`) | 7 183,99 $ | 1 171,96 $ | 1/9 | 7 804 | Moyenne tirée par DOGEEUR ; forte rotation |
| DQN V2 (`λ=0,02`, prétraitement corrigé) | 161 637,13 $ | 1 402,45 $ | 4/9 | 7 155 | DOGEEUR atteint 1 366 606,83 $ ; moyenne non représentative |
| QRDQN V2 (`λ=0,02`, 50 quantiles) | 10 011,39 $ | 1 520,31 $ | 6/9 | 9 087 | Meilleure médiane et davantage de victoires, mais rotation élevée |
| QRDQN V3 (`λ=0,05`, levier conservé, 1,2 M timesteps) | 23 358,99 $ | — | 4/9 | 5 835 | Gains concentrés sur BTCUSD et ETHUSD ; liquidation sur DOGEEUR |
| QRDQN V4 (`λ=0,03`, sans levier) | 19 138,55 $ | environ 1 410,01 $ | 5/9 | 3 525 | Pas de liquidation ; moyenne fortement influencée par DOGEEUR |

### 3.1 DQN V1 — baseline

Avec une pénalité de rotation de 0,005, DQN V1 atteint une moyenne de 7 183,99 $, mais ne bat Buy & Hold que sur DOGEEUR. Hors DOGEEUR, sa moyenne est de 2 111,87 $, contre 3 299,56 $ pour Buy & Hold. Les 7 804 changements de position révèlent un turnover important.

### 3.2 DQN V2 — prétraitement corrigé et pénalité renforcée

La correction de `feature_z_ret_168` et le passage de la pénalité à 0,02 améliorent la médiane et portent le nombre de victoires à quatre sur neuf. La moyenne de 161 637,13 $ est toutefois presque entièrement expliquée par DOGEEUR (1 366 606,83 $). Hors DOGEEUR, la moyenne de DQN V2 est de 11 015,91 $. Les drawdowns crypto restent élevés.

### 3.3 QRDQN V2 — apprentissage distributionnel

À configuration comparable à DQN V2, le remplacement de DQN par QRDQN (50 quantiles) porte les victoires contre Buy & Hold à six sur neuf et la médiane à 1 520,31 $. La moyenne hors DOGEEUR est de 7 738,33 $. Le compromis s'accompagne de 9 087 changements de position, soit davantage que DQN V2, ce qui pénalise notamment certains actifs peu volatils.

### 3.4 QRDQN V3 — pénalité forte et entraînement prolongé

La pénalité de 0,05 réduit les changements de position à 5 835 et l'entraînement est prolongé à 1,2 million de timesteps. Malgré une moyenne rapportée de 23 358,99 $, le modèle ne bat Buy & Hold que sur quatre actifs. Le maintien du levier contribue à une liquidation sur DOGEEUR ; cette configuration n'est donc pas retenue comme compromis de risque.

### 3.5 QRDQN V4 — suppression du levier

La grille d'actions est réduite à `[0.0, 0.5, 1.0]` et la pénalité fixée à 0,03. Les neuf séries atteignent leur fin, cinq actifs sur neuf dépassent Buy & Hold et les changements de position baissent à 3 525. Le résultat moyen rapporté est de 19 138,55 $, mais DOGEEUR termine à 143 287,30 $. Hors DOGEEUR, la moyenne rapportée est d'environ 3 620 $ contre 3 299,56 $ pour Buy & Hold. Le résultat est plus équilibré que les scores extrêmes de DQN V2, mais demeure concentré et in-sample.

## 4. Expérience gamma=0,999 — run WandB `bbrc8f10`

Cette expérience vise à comparer QRDQN V2 (`gamma=0,99`) à une valeur de `gamma=0,999`. Le script conserve les autres principaux réglages : 50 quantiles, actions `[0.0, 0.5, 1.0, 1.5]`, pénalité 0,02, mêmes features, seed 42 et budget demandé de 800 000 timesteps.

Le run s'est terminé à **785 292 timesteps**, soit environ **98,2 %** du budget, et non à 800 000. Le journal WandB indique une fin de processus avec code de sortie 0, sans expliquer pourquoi l'entraînement s'est arrêté avant le budget demandé.

Le résumé WandB contient les métriques suivantes pour le dernier épisode rapporté :

| Métrique de l'épisode | Valeur |
|---|---:|
| Valeur finale | 1 141,93 $ |
| Rendement | +14,19 % |
| Drawdown maximal | -26,24 % |
| Changements de position | 237 |
| Position moyenne | 0,959 |
| Nombre de pas | 3 325 |

**Ces valeurs ne constituent pas une évaluation finale déterministe sur les neuf actifs.** Le callback du script `agent_QRDQN_3.py` enregistre les statistiques quand un épisode d'entraînement se termine ; l'environnement d'entraînement utilise des positions initiales aléatoires et l'agent peut encore explorer. Le résumé représente donc un épisode isolé, et non une moyenne comparable aux tableaux d'évaluation déterministe. Aucun tableau par actif ni évaluation `epsilon=0` n'est présent dans les fichiers de cette run. En conséquence, `bbrc8f10` est conservé comme expérience exploratoire et n'est pas classé dans le tableau des performances.

La courbe d'entraînement s'améliore : la récompense moyenne des épisodes passe d'environ -19 100 au début à -2 051 à la fin du journal, et la loss QRDQN passe d'environ 74 à 14. Ces tendances décrivent l'entraînement, mais ne remplacent pas une évaluation hors exploration.

Run WandB : <https://forge.coreweave.com/wandb/MLLT-Reinforcement-learning-S9-CPE/MLLT-Reinforcement-learning-S9-CPE/runs/bbrc8f10>

## 5. Conclusion et limites

Les expériences mettent en évidence plusieurs compromis :

1. Une normalisation cohérente des horizons temporels améliore les résultats de DQN.
2. QRDQN V2 obtient le meilleur nombre de victoires et la meilleure médiane parmi les expériences principales comparées, au prix d'une rotation élevée.
3. Une pénalité forte réduit le turnover, mais peut rendre la politique trop inertielle.
4. Le levier amplifie les gains et les pertes et peut entraîner une liquidation. QRDQN V4 l'évite, sans supprimer le risque de concentration ni l'overfitting.
5. Modifier `gamma` est une hypothèse intéressante à tester, mais le run `bbrc8f10` ne fournit pas de score final comparable : il est incomplet et son résumé ne correspond qu'à un épisode d'entraînement.

Les limites générales sont l'utilisation de données historiques seulement, l'absence de séparation temporelle hors échantillon, la faible diversité des actifs, l'évaluation avec une seed principale et la simplification des frictions de marché. Les performances passées ne garantissent pas les performances futures ; ce travail est pédagogique et ne constitue pas un conseil financier.

## 6. Score à communiquer et lien WandB

- **Meilleur score moyen brut documenté :** 161 637,13 $ pour DQN V2, fortement dominé par DOGEEUR (1 366 606,83 $).
- **Configuration retenue comme compromis de risque :** QRDQN V4, moyenne rapportée de 19 138,55 $, cinq victoires sur neuf, sans levier ni liquidation observée.
- **Projet WandB :** <https://forge.coreweave.com/wandb/MLLT-Reinforcement-learning-S9-CPE/MLLT-Reinforcement-learning-S9-CPE>
- **Run gamma=0,999 (non classée) :** <https://forge.coreweave.com/wandb/MLLT-Reinforcement-learning-S9-CPE/MLLT-Reinforcement-learning-S9-CPE/runs/bbrc8f10>

Avant le rendu final, vérifier que le projet ou le rapport WandB est accessible publiquement et ajouter, si disponible, le lien direct de la run QRDQN V4.

## 7. Contenu du ZIP de rendu

Inclure les scripts source et notebooks nécessaires, ce rapport Markdown et le fichier de dépendances. Ne pas inclure `.git`, les données historiques, les caches ou fichiers cachés WandB (`.wandb`), ni les journaux d'exécution. Le modèle entraîné n'est à ajouter que si le rendu le demande explicitement.
