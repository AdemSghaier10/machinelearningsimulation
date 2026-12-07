# Système intelligent de dépistage — Simulation

Projet de Machine Learning (ESPRIT) : un système de dépistage qui combine des **modèles de risque (ANN)** et un **agent d'apprentissage par renforcement (Deep Q-Network)** qui joue le rôle de médecin de tri.

![Aperçu de la simulation](Simulation/apercu_simulation.png)

## Le parcours d'un patient

1. **Accueil** : le patient arrive avec un motif de consultation.
2. **Généraliste** : un modèle ANN donne un risque global (âge, sexe, motif).
3. **Analyses** : le modèle ANN de son motif (cardio, hépato, diabéto, néphro, dermato) donne le risque de la maladie.
4. **Tri** : l'agent DQN décide : consultation maintenant, salle d'attente ou renvoi à la maison.
5. **Spécialiste** : le médecin confirme le diagnostic.

Avec les mêmes places, l'agent trouve **55 % de malades en plus** qu'un tri par ordre d'arrivée, et renvoie moins de malades chez eux qu'une règle fixe.

## Lancer la simulation

Ouvrir `Simulation/Cabinet_depistage.html` dans un navigateur (double-clic). Aucune installation ni connexion n'est nécessaire.

- Vue **Cabinet 2D** : le cabinet vu de dessus, avec chaque étape du parcours.
- Vue **Schéma** : le même parcours sur le schéma de l'architecture.
- Vitesse de ×0,5 à ×10, choix de la stratégie (agent DQN, règle fixe, premier arrivé) et comparaison sur 60 jours.

### Version Python (optionnelle)

```bash
cd Simulation/application_streamlit
pip install -r requirements.txt
streamlit run app.py
```

## Technologies

- Entraînement : Python, TensorFlow / Keras, scikit-learn
- Simulation : HTML, CSS, JavaScript (les poids du DQN sont exportés de Keras en JSON)

## Équipe

Chiraz Zinelabedine · Mohamed Amine Hanachi · Mootaz Zarai · Adem Sghaier · Nour Sellami · Hayder Naouali

Encadrante : Mme Oumaima Guasmi — ESPRIT

*Projet pédagogique : ce n'est pas un outil de diagnostic médical.*
