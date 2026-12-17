# Travailler sur le recalage

- Commencer par le test synthétique CPU du [README](README.md). Le [guide de reprise](REPRISE.md) donne les conventions et la carte des points d’entrée.
- Garder le lien entre le code, le manifeste, les sorties et la campagne. Toute modification du code, des paramètres ou des entrées exige un nouveau dossier de calcul. Une release historique sert au rejeu de ses propres résultats.
- Sur la station, lire `~/vqa/README_STARTUP.md` et employer un environnement isolé. Pour toute exécution GPU, utiliser le créneau convenu, son fichier de réservation et le verrou commun prévu pour la campagne.
- Utiliser des exemples synthétiques dans Git. Conserver les volumes, champs, repères, rendus et réponses individuelles sur la station autorisée.
- Préserver les partitions et les conventions de transformation. Les cas du pilote servent aux réglages. Un échec de génération reste dans la couverture et ne reçoit aucune note. Le modèle reçoit le rendu et la consigne. Les références TRE/Jacobien restent dans l’analyse.
