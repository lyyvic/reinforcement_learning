# reinforcement_learning

## QR-DQN avec pénalité de changement de position

Depuis la racine du dépôt, lancez l'entraînement avec :

```sh
python src/agent_QRDQN_penalite_0_05.py
```

Le run utilise les features de `src/preprocess_qrdqn.py`, tous les datasets
disponibles, 1 200 000 timesteps et une pénalité de `0.05 * abs(delta_position)`.
Ses hyperparamètres QR-DQN et son projet WandB sont configurés dans le script.
Le modèle est enregistré sous
`models/qrdqn_v2_midterm_full_datasets_pen005_1200000`.

Après l'entraînement, évaluez le modèle sur l'historique complet de chaque actif :

```sh
python src/eval_QRDQN_penalite_0_05.py
```

## QR-DQN avec positions réduites et pénalité de 0,03

Cette expérience reprend les hyperparamètres QR-DQN précédents, avec
`n_quantiles=50`, les positions `[0.0, 0.5, 1.0]`, une pénalité de changement
de position de `0.03 * abs(delta_position)`, `700 000` timesteps et une
fraction d'exploration de `0.25`. Elle utilise toutes les données prétraitées,
sans split train/test, et enregistre le run dans WandB.

```sh
python src/agent_QRDQN_penalite_0_03.py
python src/eval_QRDQN_penalite_0_03.py
```

Le modèle est enregistré sous
`models/qrdqn_v2_midterm_full_datasets_pen003_700000`.