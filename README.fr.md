# MaterIA — évaluer des phrases selon les 26 catégories SASB

*[English version](README.md). Le programme affiche ses messages en anglais ; les
exemples de sortie ci-dessous sont donc reproduits tels quels.*

MaterIA lit un tableur de phrases et ajoute, pour chaque phrase :

- un **score** pour chacune des 26 catégories générales d’enjeux (*General Issue
  Categories*) de SASB — à quel point la phrase traite de cette catégorie ;
- un **indicateur de matérialité** pour chacune de ces 26 catégories — si la
  catégorie est matérielle *pour le secteur d’activité de cette entreprise*, selon
  les normes SASB elles-mêmes ;
- un nombre de **matérialité globale** qui combine les catégories pertinentes pour
  ce secteur ;
- une colonne de **statut** qui indique si le secteur a pu être identifié ;
- l’**identifiant des poids** du modèle exact qui a produit la ligne.

Aucune connaissance de Python n’est nécessaire. Il suffit de savoir ouvrir un
terminal, de lancer une commande d’installation une seule fois, puis une commande
par fichier.

---

## Sommaire

1. [Installation](#1-installation)
2. [Premier lancement](#2-premier-lancement)
3. [Contenu du fichier de sortie](#3-contenu-du-fichier-de-sortie)
4. [Préparer le fichier source](#4-préparer-le-fichier-source)
5. [Une phrase par ligne — le piège le plus fréquent](#5-une-phrase-par-ligne--le-piège-le-plus-fréquent)
6. [Origine du code sectoriel](#6-origine-du-code-sectoriel)
7. [Choix du modèle](#7-choix-du-modèle)
8. [Identification des poids](#8-identification-des-poids)
9. [Gros fichiers et grappes de calcul](#9-gros-fichiers-et-grappes-de-calcul)
10. [En cas de problème](#10-en-cas-de-problème)
11. [Pour un collègue qui lit le code](#11-pour-un-collègue-qui-lit-le-code)

---

## 1. Installation

MaterIA a besoin de **deux** paquets que vous n’avez probablement pas encore :
PyTorch (qui exécute le modèle) et Transformers (qui le charge). Tout le reste est
installé avec ces deux-là. En particulier, MaterIA n’a **pas** besoin de pandas.

Ouvrez un terminal dans ce dossier et lancez :

```bash
pip install -r requirements.txt
pip install -e .
```

C’est toute l’installation. Elle vous donne trois nouvelles commandes :
`materia-lite`, `materia-large` et `materia-split`.

**Si votre ordinateur portable n’a pas de carte graphique NVIDIA** (c’est le cas de
tous les Mac et de la plupart des portables fournis par les universités),
installez d’abord la version de PyTorch pour processeur seul — environ dix fois
plus légère, et tout à fait suffisante pour MaterIA-Lite :

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

**Si vous préférez ne rien installer du tout**, utilisez le notebook Colab
`colab/MaterIA_Colab.ipynb`. Il fonctionne dans un navigateur web, sur n’importe
quel ordinateur, sans installation ni carte graphique. Téléversez votre CSV,
exécutez les cellules, téléchargez le résultat.

### Deux options facultatives

Elles ne sont utiles que si vous vous servez de la fonction correspondante :

| Pour… | lancez |
|---|---|
| lire ou écrire directement des fichiers `.xlsx` | `pip install -e ".[excel]"` |
| lire ou écrire des fichiers `.parquet` (section 9) | `pip install -e ".[parquet]"` |
| les deux | `pip install -e ".[all]"` |

Si vous les omettez, MaterIA vous indique précisément laquelle installer au moment
où vous en avez besoin. Enregistrer votre tableur au format CSV depuis Excel évite
entièrement la première.

### Obtenir le modèle

Le logiciel et les poids sont distribués séparément : les poids sont trop
volumineux pour un dépôt de code, et ils ont leur propre DOI. Chaque page de
publication liste les versions publiées avec leur identifiant de poids (section 8).

| modèle | taille | où |
|---|---|---|
| **MaterIA-Large** | 1,7 Go | <https://doi.org/10.5281/zenodo.22005141> |
| **MaterIA-Lite** | 376 Mo | pas encore publié ; le DOI réservé est `10.5281/zenodo.22005195` |

Décompressez l’archive dans le dossier propre à MaterIA ; elle y est trouvée
automatiquement :

```
~/.cache/materia/materia-large/
```

(Définissez `MATERIA_CACHE_DIR` pour placer ce dossier ailleurs.)

Si vous préférez laisser le modèle là où il se trouve déjà, indiquez-le une fois
par session de terminal :

```bash
export MATERIA_LARGE_DIR=/chemin/vers/le/modele
```

(Sous Windows PowerShell : `$env:MATERIA_LARGE_DIR="C:\chemin\vers\le\modele"`.)

Ou à chaque exécution, avec `--model-dir`. MaterIA cherche exactement dans cet
ordre — `--model-dir`, puis la variable d’environnement, puis le dossier de
cache — et si aucun des trois ne contient de modèle, il vous indique les trois.

---

## 2. Premier lancement

Le dossier `examples/` contient des fichiers d’exemple. Essayez-en un :

```bash
materia-lite examples/example_sentences.csv -o scored.csv
```

Une barre de progression s’affiche, puis un résumé comme celui-ci :

```
MaterIA -- MaterIA-Lite
  input        /home/you/materia_launcher/examples/example_sentences.csv
  text column  'text'
  lookup       none (industries come from your own 'sics' column)
  weights      MaterIA-Lite a1b2c3d4e5f6  = published MaterIA-Lite v1.0.0
  rows         6  (6 distinct sentences)

----------------------------------------------------------------------
RUN SUMMARY
----------------------------------------------------------------------
  weights              MaterIA-Lite a1b2c3d4e5f6  = published MaterIA-Lite v1.0.0
  materiality mapping  sics-sasb-2026-08-10
  launcher             1.0.0
  device               cuda

  rows in              6
  rows scored          6

  industry code came from
    your own column    6
    the lookup table   0
    nowhere            0

  materiality_status
    ok                   6

  written              /home/you/scored.csv
  run details          /home/you/scored.manifest.json
----------------------------------------------------------------------
```

Ouvrez `scored.csv` dans Excel. **Lisez toujours le résumé d’exécution**
(*RUN SUMMARY*). C’est le seul endroit qui vous dit combien de lignes ont
réellement reçu une réponse de matérialité.

Deux fichiers sont écrits : vos résultats, et un fichier `.manifest.json` qui
enregistre exactement quel modèle, quelle table de matérialité et quels réglages
les ont produits. Conservez-le avec les résultats — c’est lui qui rend l’exécution
reproductible dans un an.

---

## 3. Contenu du fichier de sortie

Vos propres colonnes viennent d’abord, inchangées. MaterIA ajoute ensuite
toujours **les mêmes 55 colonnes**, dans le même ordre, quel que soit votre
fichier d’entrée :

| combien | colonnes | contenu |
|---|---|---|
| 26 | `score_GHG`, `score_AQ`, … `score_BMR` | à quel point la phrase traite de cette catégorie, entre 0 et 1. **Toujours rempli.** |
| 26 | `material_GHG`, `material_AQ`, … `material_BMR` | 1 si cette catégorie est matérielle pour le secteur de l’entreprise, 0 sinon |
| 1 | `overall_materiality` | les catégories pertinentes pour ce secteur, combinées en un seul nombre |
| 1 | `materiality_status` | `ok`, `missing_sics` ou `invalid_sics:<ce que vous avez écrit>` |
| 1 | `model` | le modèle et l’identifiant de poids qui ont produit la ligne, p. ex. `MaterIA-Large a1b2c3d4e5f6` (section 8) |

MaterIA ajoute aussi une colonne `sics` qui montre le code sectoriel réellement
utilisé, afin que le fichier reste compréhensible quand vous le rouvrez des mois
plus tard.

### Les scores et les indicateurs répondent à des questions différentes

`score_WWM` répond à la question *« cette phrase parle-t-elle de l’eau ? »*.
`material_WWM` répond à *« l’eau compte-t-elle pour ce secteur, selon SASB ? »*.
Une phrase peut obtenir un score élevé dans une catégorie qui n’est pas matérielle
pour l’entreprise — c’est un résultat qui a du sens, pas une erreur. C’est pourquoi
**les 26 scores sont toujours fournis**, même lorsqu’ils sont exclus de la mesure
globale.

`overall_materiality` ne combine que les catégories où `material_* = 1`. Il s’agit
d’un OU bruité (*noisy-OR*) : `1 − (1−p₁)(1−p₂)…`. Autrement dit : la valeur tend
vers 1 dès que la phrase traite de *l’une quelconque* des catégories matérielles du
secteur, et plusieurs signaux faibles s’additionnent au lieu que seul le plus fort
l’emporte.

### Les lignes de zéros sont une alarme délibérée

Si `materiality_status` ne vaut pas `ok`, alors les 26 indicateurs `material_*`
valent `0` et `overall_materiality` vaut `0`.

**Ce n’est pas un score de zéro. Cela signifie que MaterIA n’a pas pu déterminer
le secteur de l’entreprise**, et qu’il a donc refusé de deviner quelles catégories
sont matérielles. La raison est écrite dans `materiality_status`, dans le fichier,
de sorte qu’un coauteur qui ouvre le tableur l’an prochain peut la voir sans vous
la demander.

| statut | signification | que faire |
|---|---|---|
| `ok` | secteur identifié, les indicateurs sont réels | rien |
| `missing_sics` | aucun code sectoriel et aucun identifiant d’entreprise reconnu | voir la section 6 |
| `invalid_sics:XYZ` | vous avez fourni `XYZ`, qui n’est pas un code sectoriel SASB | le vérifier dans `materia_core/data/sics_industry_list.csv` |

Si **aucune** ligne ne peut être rattachée à un secteur, MaterIA n’écrit aucun
fichier et vous explique pourquoi. Un tableur rempli de zéros est pire que pas de
tableur du tout.

Si vous ne voulez que les 26 scores et comptez rattacher les secteurs vous-même
plus tard, indiquez-le avec `--allow-no-industry`. Chaque ligne reçoit alors ses
scores, et son `materiality_status` explique pourquoi les indicateurs valent 0.

---

## 4. Préparer le fichier source

Un fichier `.csv`, `.xlsx` ou `.parquet` avec une ligne d’en-tête et **une phrase
par ligne**. Si vous avez plutôt des documents entiers ou des paragraphes, mettez-en
un par ligne et ajoutez `--split-sentences` (section 5). Au-delà d’environ un
million de lignes, voir la section 9.

**La colonne de texte.** MaterIA la trouve automatiquement si elle s’appelle
`text`, `sentence`, `content`, `disclosure`, `statement`, `paragraph` ou un nom
semblable. S’il ne peut pas trancher — ou si deux colonnes pourraient convenir —
il s’arrête et vous demande laquelle, sans deviner :

```bash
materia-lite mydata.csv -o scored.csv --text-column "Sentence Text"
```

**Tout ce que vous avez déjà** — identifiants d’entreprise, années, identifiants
de dépôt — est recopié tel quel dans la sortie, pour que vous puissiez rattacher
les résultats à votre panel.

**Le secteur.** Soit une colonne `sics`, soit une colonne d’identifiant
d’entreprise (`ticker`, `cik`, …) — voir la section 6.

---

## 5. Une phrase par ligne — le piège le plus fréquent

MaterIA évalue **une phrase à la fois**. C’est sur cela qu’il a été entraîné.

Si vous lui donnez un paragraphe, un bloc de rapport de gestion (MD&A) ou un dépôt
entier dans une seule cellule, vous obtiendrez quand même des nombres, et ils
paraîtront plausibles. Ils n’auront simplement pas beaucoup de sens : le modèle lit
au plus 256 jetons (*tokens*) et ignore le reste sans le signaler, et le score
décrit un mélange de plusieurs affirmations au lieu d’une seule.

**C’est le mode d’échec à surveiller, parce que rien n’a l’air cassé.**

MaterIA vérifie donc chaque exécution. Lorsqu’au moins 10 % de vos lignes
contiennent plus d’une phrase, il vous avertit bien en évidence, en indiquant
combien de lignes sont concernées et la commande exacte pour corriger :

```
!!  WARNING -- this does not look like one sentence per row.

MaterIA scores ONE SENTENCE at a time. Of your 4,120 rows:
    3,880 (94%) contain two or more sentences
    2,145 are longer than 256 tokens and will be CUT SHORT
        longest row seen: 4,905 tokens

A score for a paragraph is not a score for any one of its sentences.
To score sentence by sentence, split the text first:

    materia-split "mydata.csv" -o sentences.csv --text-column "text"

then run this command again on sentences.csv. Or do both in one step:
run this same command again with --split-sentences added.

This run continues and scores each row as it is.
```

En dessous de 10 %, aucun avertissement. Le contrôle compte les fins de phrase, et
des abréviations comme « U.S. » ou « J.P. Morgan » ressemblent pour lui à des fins
de phrase ; dans un fichier qui est déjà à une phrase par ligne, il compte donc
encore quelques pour cent de lignes, et un avertissement porterait alors sur les
abréviations, pas sur vos données. Les décomptes sont toujours enregistrés dans le
manifeste (`sentence_length_check`). Les lignes de plus de 256 jetons sont mesurées
exactement, avec le propre découpeur en jetons (*tokenizer*) du modèle ; elles font
donc l’objet d’une note d’une ligne dès qu’il y en a.

### Découpage uniquement sur demande

Le découpage **change votre nombre de lignes** — 4 120 paragraphes deviennent
peut-être 38 000 phrases. Si MaterIA le faisait de lui-même, le fichier obtenu ne
correspondrait plus au jeu de données auquel vous l’avez rattaché. Et un court
paragraphe est parfois justement l’unité que vous voulez évaluer. MaterIA ne
découpe donc jamais sans que vous le demandiez, de l’une de ces deux façons.

**En une étape.** Ajoutez `--split-sentences` à la commande d’évaluation, et
mettez un document (ou un paragraphe) entier par ligne :

```bash
materia-lite mydocs.csv -o scored.csv --split-sentences
```

**En deux étapes**, si vous voulez examiner les phrases avant de les évaluer :

```bash
materia-split mydocs.csv -o sentences.csv
materia-lite sentences.csv -o scored.csv
```

Les deux donnent le même fichier. Chaque ligne de sortie est une phrase ; toutes
vos autres colonnes y sont recopiées, et deux colonnes sont ajoutées à leur suite :

| colonne | signification |
|---|---|
| `document_index` | la ligne d’entrée dont provient la phrase, la première ligne de données valant 0 |
| `sentence_index` | la position de la phrase dans cette ligne, à partir de 0 |

Pour revenir à vos documents, regroupez par `document_index` (ou par vos propres
colonnes d’identifiant). Une ligne sans texte donne une ligne vide, de sorte que
chaque ligne d’entrée reste présente. Le résumé d’exécution et le manifeste
(`split_sentences`) indiquent les deux décomptes.

### Le découpeur de phrases

C’est le découpeur qui a servi à découper le propre corpus d’entraînement de
MaterIA : vos documents sont donc coupés aux mêmes endroits que le corpus du
modèle. Il repose sur des règles de ponctuation et ne nécessite aucun paquet
supplémentaire. Avant de découper, il répare les caractères mal décodés (`â€™`
au lieu d’une apostrophe), et il traite les puces (•, ▪, …) et les sauts de ligne
comme des fins de phrase, de sorte qu’une liste à puces donne une phrase par
élément. Un saut de ligne suivi d’une minuscule est un retour à la ligne à
l’intérieur d’une phrase ; il est donc recollé. Un point après une abréviation
courante (« Inc. », « Dr. », « e.g. ») ou une initiale (« J. ») n’est pas une fin
de phrase. Les règles d’abréviation sont celles de l’anglais, langue du corpus
d’entraînement.

---

## 6. Origine du code sectoriel

Une catégorie est matérielle *pour un secteur*. MaterIA doit donc connaître le
**secteur SICS®** de chaque entreprise — la classification sectorielle propre à
SASB, avec des codes comme `CG-AA` (Apparel, Accessories & Footwear) ou `TC-HW`
(Hardware). Les 77 secteurs sont listés dans
`materia_core/data/sics_industry_list.csv`, avec les catégories que SASB juge
matérielles pour chacun.

Vous pouvez le fournir de deux façons, et MaterIA les essaie dans cet ordre :

**1. Une colonne `sics` dans votre fichier.** Le plus simple, et cela fonctionne
toujours.

**2. Votre propre table identifiant → SICS.** Aucune base de données n’est indexée
par SICS — les données comptables utilisent des tickers, des CIK, des PERMNO. Si
vous disposez déjà d’une table qui relie ces identifiants aux secteurs SICS,
indiquez-la à MaterIA : il déterminera le secteur de toute ligne dont un nom de
colonne correspond à un type d’identifiant connu de votre table. Il gère les
désagréments habituels : les zéros en tête des CIK, et les CIK qu’Excel a
convertis en nombres.

```bash
materia-large input.csv -o out.csv --lookup /chemin/vers/identifier_to_sics.csv
export MATERIA_SICS_LOOKUP=/chemin/vers/identifier_to_sics.csv   # ou une fois, pour toutes les exécutions
```

La table est au format long, une ligne par identifiant, avec les colonnes
`identifier_type`, `identifier`, `sics_code` et, facultativement, `company_name`.
Une entreprise qui a à la fois un ticker et un CIK occupe deux lignes. Si le même
identifiant apparaît deux fois avec des secteurs différents, MaterIA refuse de
s’exécuter et nomme le conflit, sans en choisir un en silence.

Le résumé d’exécution indique toujours combien de lignes proviennent de chaque
source.

**Votre propre colonne l’emporte, même lorsqu’elle est fausse.** MaterIA lit
d’abord la colonne `sics` et ne se rabat sur la table de correspondance que pour
les lignes où cette colonne est vide. Une ligne contenant `BANKING` — qui n’est pas
un code SICS — est donc signalée comme `invalid_sics:BANKING`, même si la même
ligne contient un `cik` que la table aurait pu résoudre. C’est délibéré : une
valeur que vous avez saisie est une déclaration sur cette ligne, et la remplacer
discrètement masquerait une erreur systématique dans votre fichier derrière des
résultats d’apparence correcte. Videz les cellules erronées et la table prend le
relais.

> **MaterIA ne fournit aucune table entreprise → secteur, et c’est délibéré.**
> Ce qui est fourni, c’est la correspondance secteur → catégories matérielles,
> que publie la Fondation IFRS et qui ne contient aucune donnée au niveau des
> entreprises. La correspondance entreprise → SICS est un autre actif : la
> Fondation IFRS vend la correspondance complète, et les fichiers de fournisseurs
> qui en contiennent une sont des produits sous licence. En redistribuer une copie
> dérivée reviendrait à transmettre sous notre nom les données de quelqu’un
> d’autre, et fournir un substitut factice inviterait à de vraies exécutions sur
> des secteurs inventés.
>
> **Pour trouver le secteur d’une entreprise**, cherchez-la par nom, ticker ou
> ISIN dans le *Materiality Finder* du SASB Standards Navigator :
> <https://navigator.sasb.ifrs.org>. Il est gratuit et fait autorité. Pour tout un
> univers d’entreprises, il vous faut la correspondance sous licence — une
> recherche gratuite entreprise par entreprise n’autorise pas l’extraction de
> milliers de lignes.

---

## 7. Choix du modèle

Il y a deux commandes, et non une commande avec une option, parce qu’une option
oubliée sur une exécution de deux heures coûte cher, alors qu’un second nom de
commande ne coûte rien.

| | `materia-lite` | `materia-large` |
|---|---|---|
| ce que c’est | un modèle, 26 catégories | un modèle, 26 catégories |
| téléchargement | ~376 Mo | ~1,7 Go |
| fonctionne sur un portable sans carte graphique | oui | pas raisonnablement |
| carte graphique minimale | — | 4 Go |
| à utiliser pour | presque tout | les scores les plus précis |
| publié | **pas encore** | oui |

**MaterIA-Lite n’est pas encore publié.** D’ici là, `materia-large` est la commande
à utiliser, et le reste de ce document s’y applique sans changement : mêmes
arguments, mêmes 55 colonnes de sortie. Là où un exemple ci-dessous indique
`materia-lite`, utilisez `materia-large`.

Les deux prennent exactement les mêmes arguments et produisent exactement les
mêmes colonnes.

**Impossible d’utiliser le mauvais sans le voir** : chaque ligne de sortie porte
le nom du modèle et l’identifiant des poids dans la colonne `model`, si bien
qu’une confusion se voit dans le fichier lui-même, et pas seulement dans
l’historique de votre terminal.

Si vous lancez `materia-large` sur une machine qui ne peut pas l’héberger, vous
obtenez une instruction, pas un plantage :

```
MaterIA-Large needs about 4 GB of GPU memory, and this machine has no usable GPU.

Use the small model instead -- same 26 categories, same output file:
    materia-lite <your file> -o <output file>
```

---

## 8. Identification des poids

La colonne `model` de chaque ligne nomme le modèle et un **identifiant de poids**,
par exemple `MaterIA-Large a1b2c3d4e5f6`. Cet identifiant est calculé par MaterIA,
au début de chaque exécution, à partir des fichiers du modèle eux-mêmes : les
poids, le découpeur en jetons et les réglages qui transforment la sortie du modèle
en scores. Deux copies du même modèle ont toujours le même identifiant, quelle que
soit leur provenance ; un modèle qui diffère d’une façon susceptible de changer un
score en a un autre. Personne ne l’attribue, il ne peut donc pas être faux.

**Les numéros de version figurent sur les pages de publication.** Chaque page
(Zenodo, Hugging Face) liste toutes les versions publiées avec leur identifiant de
poids :

| version | identifiant de poids |
|---|---|
| MaterIA-Large v1.0.0 | *(indiqué sur la page de publication)* |

MaterIA contient la même liste. Lorsque vos poids correspondent à une version
publiée, l’exécution l’indique (`= published MaterIA-Large v1.0.0`) et le
manifeste l’enregistre. Lorsque ce n’est pas le cas — une copie de prépublication,
ou un modèle modifié par quelqu’un — l’exécution fonctionne quand même et affiche
`NOT a published release`. Mieux vaut le remarquer avant de publier des résultats.

**Pour vérifier une copie du modèle** sans rien évaluer :

```bash
materia-large --identify --model-dir /chemin/vers/le/modele
```

La commande affiche l’identifiant complet et l’empreinte de chaque fichier, de
sorte qu’une différence avec la page de publication désigne le fichier en cause.

**Une version publiée n’est jamais modifiée ni retirée.** Un modèle réentraîné est
publié comme une nouvelle version, avec un nouvel identifiant, et l’ancienne reste
disponible. Un chiffre dans un article remonte donc, par l’identifiant présent
dans son fichier de sortie, aux poids exacts qui l’ont produit, et chacun peut les
télécharger pour le reproduire.

Le manifeste d’exécution (le fichier `.manifest.json` à côté de vos résultats)
enregistre trois éléments :

| quoi | fixe | exemple |
|---|---|---|
| poids | le modèle, par son identifiant de poids complet | `MaterIA-Large a1b2c3d4e5f6…` |
| table de correspondance | la matrice de matérialité SASB, que SASB révise lui-même | `sics-sasb-2026-08-10` |
| lanceur | ce programme | `1.0.0` |

---

## 9. Gros fichiers et grappes de calcul

MaterIA ne charge jamais votre fichier entier en mémoire ; il évalue donc des
millions de lignes sur une machine ordinaire : un fichier de 16,7 millions de
phrases a demandé environ 2 Go de mémoire vive, plus le modèle. Ce qui
remplirait autrement la mémoire va dans le dossier de travail sur disque
(ci-dessous) ; pour ce fichier, il a occupé environ 5 Go, libérés à la fin de
l’exécution.

**Utilisez Parquet pour les gros fichiers.** La lecture et l’écriture prennent une
fraction du temps du CSV, et vos propres colonnes conservent leurs types (les dates
restent des dates) :

```bash
pip install -e ".[parquet]"
materia-large calls.parquet -o calls_scored.parquet --text-column sentence
```

**Chaque phrase distincte est évaluée une seule fois.** Les phrases répétées
(« Thank you. », « Next question, please. ») reçoivent le score de leur première
occurrence : un fichier contenant beaucoup de répétitions s’exécute plus vite, et
une phrase répétée a toujours le même score. Le résumé d’exécution indique le
nombre de phrases distinctes.

**Une exécution interrompue reprend.** Pendant le travail, MaterIA enregistre sa
progression dans un dossier à côté du fichier de sortie, `<sortie>.work`, toutes
les 100 000 phrases. Relancez la même commande et il reprend à la dernière
sauvegarde. Le dossier est supprimé une fois le fichier de sortie écrit ;
`--keep-work` le conserve. Le dossier sait à quel fichier, quel modèle et quels
réglages il appartient, et MaterIA refuse d’en réutiliser un qui provient d’une
autre exécution. Placez-le ailleurs avec `--work-dir` (sur une grappe de calcul,
utilisez l’espace *scratch*), et changez l’intervalle de sauvegarde avec
`--chunk-rows`.

Sur une grappe de calcul, une tâche qui manque de temps ou qui est préemptée peut
donc simplement être resoumise. Un script Slurm minimal :

```bash
#!/bin/bash
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --requeue

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
materia-large calls.parquet -o calls_scored.parquet \
    --model-dir /chemin/vers/materia-large \
    --work-dir "$SCRATCH/materia_work"
```

**La taille des lots est mesurée, une fois par machine.** Le nombre de phrases qui
tiennent en même temps sur la carte graphique, et le nombre nécessaire pour qu’elle
atteigne sa pleine vitesse, dépendent de la carte. La première fois que MaterIA
évalue un gros fichier (10 000 phrases distinctes ou plus) sur une carte graphique,
il passe quelques secondes à le mesurer et écrit la réponse dans
`calibration.json`, dans le dossier du lanceur. Les exécutions suivantes la
relisent. Chaque réponse est liée à une empreinte du matériel et du logiciel sur
lesquels elle a été mesurée — modèle et mémoire de la carte graphique, versions de
PyTorch et de CUDA, architecture du modèle — et n’est utilisée que si cette
empreinte correspond : une copie du dossier sur un autre ordinateur refait donc la
mesure au lieu d’emprunter une réponse erronée.

MaterIA n’écrit rien en dehors de son propre dossier, de votre fichier de sortie et
du dossier de travail. S’il est installé là où il ne devrait pas écrire (un simple
`pip install` dans le répertoire site-packages de Python), il ne conserve pas le
journal et refait la mesure à chaque grosse exécution ; définissez
`MATERIA_CALIBRATION_LOG=/un/fichier.json` pour le conserver ailleurs.
`--recalibrate` refait la mesure ; `--batch-size N` saute toute cette étape et
utilise N.

Si la carte graphique manque malgré tout de mémoire (parce qu’un autre programme
s’est mis à l’utiliser), MaterIA divise ses lots par deux pour le reste de
l’exécution et continue. Il évalue les phrases les plus longues en premier : le
problème apparaît donc dès la première minute, et non après des heures.

**Excel** contient au plus 1 048 575 lignes. MaterIA le vérifie avant de commencer
l’évaluation et vous demande de choisir `.csv` ou `.parquet` pour tout fichier plus
grand.

---

## 10. En cas de problème

MaterIA ne vous montre jamais de trace d’erreur Python (*traceback*) pour un
problème lié à vos données. Il vous dit ce qui ne va pas, ce que votre fichier
contient réellement et ce qu’il faut faire. Si vous voyez *malgré tout* une trace
d’erreur, c’est un bogue — merci de le signaler.

| ce que vous voyez | que faire |
|---|---|
| `I cannot tell which column holds the sentences` | ajoutez `--text-column "<nom>"` |
| `Not one row in your file could be matched to a SASB industry` | ajoutez une colonne `sics` ou `ticker` — section 6 |
| `WARNING -- this does not look like one sentence per row` | ajoutez `--split-sentences`, ou lancez `materia-split` — section 5 |
| `MaterIA-Large needs about 4 GB of GPU memory` | utilisez plutôt `materia-lite` |
| `The GPU ran out of memory` | MaterIA a déjà réduit ses lots à une phrase : fermez les autres programmes qui utilisent la carte graphique, ou utilisez `materia-lite` |
| `Reading Excel files needs one extra package` | `pip install openpyxl`, ou enregistrez au format CSV |
| une longue pause silencieuse au démarrage | le modèle se charge ; la barre de progression suit |

---

## 11. Pour un collègue qui lit le code

```
materia_core/
  run.py           tout le traitement, dans l'ordre où il se déroule ; les deux commandes appellent run()
  tables.py        lecture/écriture de .csv, .xlsx et .parquet, par blocs
  lookup.py        identifiant -> SICS ; l'interface de correspondance interchangeable
  materiality.py   la matrice SASB, les indicateurs, le OU bruité
  scoring.py       chargement d'un modèle et production de 26 probabilités
  identity.py      l'identifiant de poids : une empreinte de ce qui détermine les scores
  calibration.py   la mesure de la taille des lots, une fois par machine
  splitter.py      le découpeur de phrases et `materia-split`
  length_check.py  la détection de documents fournis à un modèle de phrases
  taxonomy.py      les 26 catégories et le contrat de sortie
  version.py       les familles de modèles et la table des poids publiés
  data/            la matrice SASB et la liste des secteurs (aucune donnée d'entreprise)
tests/
  test_end_to_end.py    comportement : les trois statuts, le contrat, les garde-fous
  test_dependencies.py  prouve que la liste des dépendances est exacte (voir ci-dessous)
```

Les deux commandes sont un seul appel à `materia_core.run.run()` avec une valeur
différente de `variant`. Il n’y a aucune autre différence entre elles.

**Dépendances.** `torch` et `transformers` uniquement. `numpy`, `tqdm`,
`safetensors` et `tokenizers` arrivent comme dépendances de `transformers` ;
pandas n’est pas utilisé du tout. `openpyxl` et `pyarrow` sont facultatifs et
importés uniquement au moment où ils servent ; le découpeur de phrases n’utilise
que la bibliothèque standard.

Cette affirmation est *testée*, pas seulement documentée :
`tests/test_dependencies.py` retire entièrement pandas, spacy, openpyxl et
sentencepiece du système d’importation de Python, puis exécute une évaluation
complète, de sorte que la liste ne peut pas dériver sans qu’on le remarque.

```bash
python tests/test_dependencies.py
python tests/test_end_to_end.py
```

**Évaluation.** Reproduit exactement le `DimScorer` de la chaîne d’entraînement :
`sigmoid(logit / temperature[head])`, avec la probabilité a priori « naturelle ».
Le recalage de cette probabilité a priori est une opération de recherche et n’est
délibérément pas proposé ici.

**La matrice de matérialité** a été extraite des points d’accès du *Materiality
Finder* de la Fondation IFRS le 2026-08-10 — 77 secteurs, 26 catégories, 421 paires
matérielles. Provenance : `materia_core/data/SICS_MAPPING_PROVENANCE.md`.
