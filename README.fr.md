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

## TL;DR

Installez une fois (section 1), téléchargez le modèle (section 1, *Obtenir le
modèle*), puis lancez **l’une** de ces deux commandes, selon ce que contient une
ligne de votre fichier.

**1. Les lignes contiennent des documents entiers ou des paragraphes : le
traitement complet.** MaterIA découpe chaque ligne en phrases, évalue chaque phrase
selon les 26 catégories, signale les catégories que SASB considère comme
matérielles pour le secteur de chaque entreprise et combine les scores signalés en
un score sectoriel :

```bash
materia-large mydocs.csv -o scored.csv --split-sentences --batch-size 32
```

**2. Les lignes contiennent déjà une phrase chacune.** MaterIA évalue chaque ligne
telle quelle, puis signale et combine exactement comme dans la commande 1 :

```bash
materia-large mysentences.csv -o scored.csv --batch-size 32
```

Sur un ordinateur sans carte graphique de 4 Go ou plus, ajoutez `--use-cpu`
(section 7).

`--batch-size 32` rend l’exécution reproductible : la même version du modèle avec
la même taille de lot donne les mêmes scores, chiffre pour chiffre, sur tout
ordinateur doté du même type de processeur (section 8). Sans cette option, MaterIA
choisit sur chaque machine une taille de lot adaptée à la vitesse.

> **MaterIA ne découpe le texte en phrases que si vous ajoutez `--split-sentences`.**
> Sans cette option, chaque ligne est évaluée telle quelle, quelle que soit sa
> longueur. Si une ligne contient un paragraphe, son score décrit le paragraphe
> dans son ensemble, et tout ce qui dépasse la limite de 256 jetons du modèle est
> coupé. MaterIA vous avertit lorsque beaucoup de lignes contiennent plus d’une
> phrase (section 5), mais il ne les découpe jamais de lui-même.

Les deux commandes écrivent un **dossier** portant le nom du fichier de sortie et la
version du modèle, qui contient deux fichiers nommés de la même façon :

```
scored_MaterIA-Large-v1.0.0/
  scored_MaterIA-Large-v1.0.0.csv             vos lignes, avec les 26 scores, les 26 indicateurs et le score sectoriel
  scored_MaterIA-Large-v1.0.0.manifest.json   le modèle, la table SASB et les réglages qui les ont produits
```

**Conservez et archivez le dossier entier.** Sans le manifeste, les résultats ne
peuvent pas être rattachés à la version du modèle, à la table SASB ni aux réglages
qui les ont produits (section 8). Chaque exécution a son propre dossier : pour
archiver ou partager une exécution, il suffit de copier un dossier.

Les deux modèles prennent les mêmes arguments : utilisez `materia-lite` au lieu de
`materia-large` pour une très grande étude sans carte graphique, ou sur un petit
ordinateur (section 7). Votre fichier doit aussi indiquer
le secteur SASB de chaque entreprise, dans une colonne `sics` ou par une table de
correspondance (section 6).

---

## Sommaire

- [TL;DR](#tldr)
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
12. [Citation](#12-citation)

---

## 1. Installation

MaterIA a besoin de **deux** paquets que vous n’avez probablement pas encore :
PyTorch (qui exécute le modèle) et Transformers (qui le charge). Tout le reste est
installé avec ces deux-là. En particulier, MaterIA n’a **pas** besoin de pandas.

Le plus simple est de l’installer depuis PyPI :

```bash
pip install MaterIA-SASB
```

Ou, dans une copie de ce dossier (depuis GitHub), ouvrez un terminal dans le
dossier et lancez :

```bash
pip install -r requirements.txt
pip install -e .
```

Dans les deux cas, c’est toute l’installation. Elle vous donne trois nouvelles commandes :
`materia-lite`, `materia-large` et `materia-split`.

**Si votre ordinateur portable n’a pas de carte graphique NVIDIA** (c’est le cas de
tous les Mac et de la plupart des portables fournis par les universités),
installez d’abord la version de PyTorch pour processeur seul — environ dix fois
plus légère, et elle fait tourner les deux modèles :

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install MaterIA-SASB
```

**Si vous préférez ne rien installer du tout**, utilisez le notebook Colab
`colab/MaterIA_Colab.ipynb`. Il fonctionne dans un navigateur web, sur n’importe
quel ordinateur, sans installation ni carte graphique. Téléversez votre CSV,
exécutez les cellules, téléchargez le résultat.

### Deux options facultatives

Elles ne sont utiles que si vous vous servez de la fonction correspondante :

| Pour… | lancez |
|---|---|
| lire ou écrire directement des fichiers `.xlsx` | `pip install "MaterIA-SASB[excel]"` |
| lire ou écrire des fichiers `.parquet` (section 9) | `pip install "MaterIA-SASB[parquet]"` |
| les deux | `pip install "MaterIA-SASB[all]"` |

(Dans une copie de ce dossier : `pip install -e ".[excel]"`, etc.)

Si vous les omettez, MaterIA vous indique précisément laquelle installer au moment
où vous en avez besoin. Enregistrer votre tableur au format CSV depuis Excel évite
entièrement la première.

### Obtenir le modèle

Le logiciel et les poids sont distribués séparément : les poids sont trop
volumineux pour un dépôt de code, et ils ont leur propre DOI. Chaque page de
publication liste les versions publiées avec leur identifiant de poids (section 8).

| modèle | taille | v1.0.0 | toutes les versions |
|---|---|---|---|
| **MaterIA-Large** | 1,7 Go | <https://doi.org/10.5281/zenodo.22005141> | <https://doi.org/10.5281/zenodo.22005140> |
| **MaterIA-Lite** | 376 Mo | <https://doi.org/10.5281/zenodo.22005195> | <https://doi.org/10.5281/zenodo.22005194> |

Dans un article, citez le DOI de la version : il désigne les poids exacts que vous
avez utilisés. Le DOI de toutes les versions mène toujours à la version la plus
récente.

Chaque enregistrement Zenodo contient les fichiers du modèle eux-mêmes.
Téléchargez-les tous et placez-les dans un même dossier, à l’intérieur du dossier
`model` de ce programme (le dossier qui contient ce document). MaterIA les trouve
alors sans aucun réglage :

```
materia_scorer/
  README.fr.md
  model/
    MaterIA-Large/     config.json, model.safetensors, head.pt, scoring_meta.json,
                       tokenizer.json, tokenizer_config.json, ...
    MaterIA-Lite/      les mêmes noms de fichiers
```

**Si vous avez installé depuis PyPI**, le dossier du programme est le paquet
installé, `materia_core`, et le dossier `model` se place à l’intérieur. Lancez
`materia-large --identify` avant de télécharger : la commande affiche le dossier
exact à utiliser.

Le dossier `model` est un dossier ordinaire : vous pouvez l’ouvrir et voir chaque
fichier téléchargé. (Définissez `MATERIA_MODEL_ROOT` pour utiliser un autre dossier
à sa place ; il doit contenir `MaterIA-Large/` et `MaterIA-Lite/` de la même façon.)

Si vous préférez laisser le modèle là où il se trouve déjà, indiquez-le une fois
par session de terminal :

```bash
export MATERIA_LARGE_DIR=/chemin/vers/le/modele
```

(Sous Windows PowerShell : `$env:MATERIA_LARGE_DIR="C:\chemin\vers\le\modele"`.)

Ou à chaque exécution, avec `--model-dir`. MaterIA cherche exactement dans cet
ordre — `--model-dir`, puis la variable d’environnement, puis le dossier
`model` — et si aucun des trois ne contient de modèle, il vous indique les trois.

---

## 2. Premier lancement

Le dossier `examples/` contient des fichiers d’exemple. Essayez-en un :

```bash
materia-lite examples/example_sentences.csv -o scored.csv --batch-size 32
```

Une barre de progression s’affiche, puis un résumé comme celui-ci :

```
MaterIA -- MaterIA-Lite
  input        /home/you/examples/example_sentences.csv
  text column  'text'
  lookup       none (industries come from your own 'sics' column)
  weights      MaterIA-Lite v1.0.0 (c817d3ad34dc)  = published MaterIA-Lite v1.0.0, DOI 10.5281/zenodo.22005195
  output       /home/you/scored_MaterIA-Lite-v1.0.0
  rows         6  (6 distinct sentences)

----------------------------------------------------------------------
RUN SUMMARY
----------------------------------------------------------------------
  weights              MaterIA-Lite v1.0.0 (c817d3ad34dc)  = published MaterIA-Lite v1.0.0, DOI 10.5281/zenodo.22005195
  materiality mapping  sics-sasb-2026-08-10
  launcher             1.0.0
  device               cuda
  batches              --batch-size: up to 8,192 tokens, 32 sentences
  to repeat exactly    same model version, --batch-size 32, on a graphics card

  rows in              6
  rows scored          6
  distinct sentences   6  (each scored once)

  industry code came from
    your own column    6
    the lookup table   0
    nowhere            0

  materiality_status
    ok                   6

  output folder        /home/you/scored_MaterIA-Lite-v1.0.0
    results            scored_MaterIA-Lite-v1.0.0.csv
    run details        scored_MaterIA-Lite-v1.0.0.manifest.json
  Keep the whole folder: the run details record the weights, the
  materiality mapping and the settings that produced these results.
----------------------------------------------------------------------
```

Ouvrez `scored_MaterIA-Lite-v1.0.0/scored_MaterIA-Lite-v1.0.0.csv` dans Excel. **Lisez toujours le résumé d’exécution**
(*RUN SUMMARY*). C’est le seul endroit qui vous dit combien de lignes ont
réellement reçu une réponse de matérialité.

`-o scored.csv` écrit un dossier qui contient deux fichiers, tous trois nommés
d’après votre nom `-o` et la version du modèle : vos résultats, et un manifeste qui
enregistre exactement quel modèle, quelle table de matérialité et quels réglages
les ont produits. Avec MaterIA-Large, `-o results/run1.parquet` écrit
`results/run1_MaterIA-Large-v1.0.0/run1_MaterIA-Large-v1.0.0.parquet` et son
`.manifest.json`. Une copie du fichier sortie de son dossier indique encore sa
version, de même que chaque ligne (section 3). Des poids qui ne sont pas une version
publiée sont nommés `unpublished` avec leur identifiant de poids, par exemple
`scored_MaterIA-Lite-unpublished-3f9a1c2b7d4e`, de sorte qu’une copie d’essai ne
peut pas passer pour une version publiée.

**Conservez le dossier entier et archivez-le comme un tout.** Le manifeste rend
l’exécution reproductible dans un an, et les résultats seuls ne peuvent pas être
rattachés au modèle ni à la table SASB qui les ont produits. Relancer la même
commande remplace les fichiers du dossier ; donnez à chaque exécution son propre
nom `-o` pour conserver les deux.

**Un dossier de sortie contient une seule exécution.** Si le dossier contient déjà
un autre fichier (par exemple `scored.csv` d’un `-o scored.csv` antérieur, alors
que vous demandez maintenant `-o scored.xlsx`), MaterIA s’arrête avant d’évaluer
et nomme ce fichier. Les résultats et le manifeste sont remplacés ensemble, en une
seule étape, et seulement une fois tous deux entièrement écrits : si le disque se
remplit ou si l’exécution est arrêtée pendant l’écriture, le dossier contient
toujours les résultats précédents avec leur propre manifeste, et la même commande
termine le travail sans évaluer de nouveau. Le manifeste enregistre aussi la taille
et l’empreinte SHA-256 de son fichier de résultats, de sorte que chacun peut
vérifier que les deux vont ensemble.

**MaterIA n’écrit jamais sur votre fichier d’entrée.** Si `-o` ramène à votre
fichier d’entrée ou à votre table de correspondance par un chemin quelconque (un
lien, ou un dossier accessible sous deux noms, comme sur beaucoup de grappes de
calcul), il s’arrête et le signale. Ne modifiez pas le fichier d’entrée pendant
qu’une exécution le traite : MaterIA vérifie chaque ligne par rapport à ce qu’il a
évalué et s’arrête si le fichier a changé.

---

## 3. Contenu du fichier de sortie

Cette section décrit le fichier de résultats, `scored_MaterIA-Lite-v1.0.0.csv` dans l’exemple
ci-dessus. Le manifeste qui l’accompagne est décrit à la section 8.

Vos propres colonnes viennent d’abord, inchangées. MaterIA ajoute ensuite
toujours **les mêmes 55 colonnes**, dans le même ordre, quel que soit votre
fichier d’entrée :

| combien | colonnes | contenu |
|---|---|---|
| 26 | `score_GHG`, `score_AQ`, … `score_BMR` | à quel point la phrase traite de cette catégorie, entre 0 et 1. **Toujours rempli.** |
| 26 | `material_GHG`, `material_AQ`, … `material_BMR` | 1 si cette catégorie est matérielle pour le secteur de l’entreprise, 0 sinon |
| 1 | `overall_materiality` | les catégories pertinentes pour ce secteur, combinées en un seul nombre |
| 1 | `materiality_status` | `ok`, `missing_sics` ou `invalid_sics:<ce que vous avez écrit>` |
| 1 | `model` | le modèle, sa version et son identifiant de poids, p. ex. `MaterIA-Large v1.0.0 (d40ccc383cdf)` (section 8). Elle reste avec la ligne quand vous fusionnez les résultats avec d’autres données. |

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
un par ligne et ajoutez `--split-sentences` (section 5). **Sans
`--split-sentences`, MaterIA ne découpe rien** : chaque ligne est évaluée telle
quelle. Au-delà d’environ un million de lignes, voir la section 9.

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

**Fichiers Excel** : seule la première feuille est lue. Si le classeur contient
d’autres feuilles, l’exécution les nomme et le manifeste les énumère.

**Encodage du texte.** Enregistrez les fichiers CSV en UTF-8 (« CSV UTF-8 » dans
« Enregistrer sous » d’Excel). Un fichier en UTF-8 à quelques octets isolés près
(une ligne collée depuis un ancien fichier Windows) est quand même lu en UTF-8 ;
chaque octet isolé est lu comme le caractère qu’il représente le plus probablement,
et l’exécution nomme les lignes concernées pour que vous puissiez les vérifier.

---

## 5. Une phrase par ligne — le piège le plus fréquent

MaterIA évalue **une phrase à la fois**. C’est sur cela qu’il a été entraîné.

> **Par défaut, MaterIA ne découpe pas votre texte en phrases.** Il évalue chaque
> ligne de votre fichier comme une unité. Le découpage n’a lieu que si vous ajoutez
> `--split-sentences` à la commande d’évaluation, ou si vous lancez d’abord
> `materia-split`. Le TL;DR en tête de ce document donne les deux commandes.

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

**MaterIA-Large est le modèle à utiliser.** Il donne les scores les plus précis,
et il fonctionne sur une carte graphique comme sur le processeur. Choisissez
MaterIA-Lite dans les deux cas du bas de ce tableau :

| votre étude | modèle | commande |
|---|---|---|
| toute taille, sur un ordinateur doté d’une carte graphique de 4 Go ou plus | MaterIA-Large | `materia-large` |
| jusqu’à 500 000 phrases environ, sur le processeur | MaterIA-Large | `materia-large --use-cpu` |
| plus de 500 000 phrases environ, sans carte graphique (plus d’une journée sur un processeur avec MaterIA-Large) | MaterIA-Lite | `materia-lite` |
| des réponses rapides sur un petit ordinateur : un portable ancien, ou moins de 8 Go de mémoire | MaterIA-Lite | `materia-lite` |

Pour une étude de plus de 500 000 phrases environ, cherchez une carte graphique
avant de choisir MaterIA-Lite : une grappe de calcul universitaire (section 9) ou
le carnet Google Colab du dossier `colab/` fait tourner MaterIA-Large sur une
carte graphique.

| | `materia-lite` | `materia-large` |
|---|---|---|
| ce que c’est | un modèle, 26 catégories | un modèle, 26 catégories |
| téléchargement | ~376 Mo | ~1,7 Go |
| carte graphique | inutile | 4 Go ou plus, ou `--use-cpu` |
| vitesse sur un processeur (ordinateur de bureau à 8 cœurs) | environ 80 000 phrases par heure | environ 20 000 phrases par heure |
| mémoire sur un processeur | environ 3,5 Go | environ 5 Go |
| publié | v1.0.0, [10.5281/zenodo.22005195](https://doi.org/10.5281/zenodo.22005195) | v1.0.0, [10.5281/zenodo.22005141](https://doi.org/10.5281/zenodo.22005141) |

Les vitesses ont été mesurées sur un Intel Core i7-10700 avec `--batch-size 32` ;
le processeur d’un portable est en général plus lent. À ces vitesses, MaterIA-Large
évalue une étude de 10 000 phrases en une demi-heure environ sur le processeur.

Les deux prennent exactement les mêmes arguments et produisent exactement les
mêmes colonnes. Là où un exemple de ce document indique `materia-lite`,
`materia-large` fonctionne de la même façon.

**Impossible d’utiliser le mauvais sans le voir** : chaque ligne de sortie porte
le nom du modèle et l’identifiant des poids dans la colonne `model`, si bien
qu’une confusion se voit dans le fichier lui-même, et pas seulement dans
l’historique de votre terminal.

**`--use-cpu`** fait évaluer une exécution sur le processeur, sur tout ordinateur.
`materia-lite` utilise le processeur de lui-même sur un ordinateur sans carte
graphique. `materia-large` y demande `--use-cpu`, afin qu’un corpus d’un million
de phrases (environ deux jours sur un processeur) ne démarre jamais sur le
processeur par surprise. Sans cette option, il s’arrête aussitôt et indique quoi
faire :

```
MaterIA-Large runs on a GPU with at least 4 GB of memory, and this machine has no usable GPU.

It also runs on the processor: add --use-cpu. An 8-core desktop processor scores about 20,000 sentences an hour; a laptop is usually slower.

Or use the small model -- same 26 categories, same output file, about three times faster on a processor:
    materia-lite <your file> -o <output file>
```

---

## 8. Identification des poids

La colonne `model` de chaque ligne nomme le modèle, sa version et un **identifiant
de poids**, par exemple `MaterIA-Large v1.0.0 (d40ccc383cdf)`, et les noms du dossier
et des fichiers de sortie portent la même version. Cet identifiant est calculé par MaterIA,
au début de chaque exécution, à partir des fichiers du modèle eux-mêmes : les
poids, le découpeur en jetons et les réglages qui transforment la sortie du modèle
en scores. Deux copies du même modèle ont toujours le même identifiant, quelle que
soit leur provenance ; un modèle qui diffère d’une façon susceptible de changer un
score en a un autre. Personne ne l’attribue, il ne peut donc pas être faux.

**Les numéros de version figurent sur les pages de publication.** Chaque page
(Zenodo, Hugging Face) liste toutes les versions publiées avec leur identifiant de
poids :

| version | identifiant de poids | DOI |
|---|---|---|
| MaterIA-Large v1.0.0 | `d40ccc383cdf9e643a3843c17ccbadd5b58952e245fae5a8288ef421beadbd94` | [10.5281/zenodo.22005141](https://doi.org/10.5281/zenodo.22005141) |
| MaterIA-Lite v1.0.0 | `c817d3ad34dc5cb5e5e1c8b9cf1d229c41c35b7eb9d23463aaad77d79388987a` | [10.5281/zenodo.22005195](https://doi.org/10.5281/zenodo.22005195) |

La colonne `model` de chaque ligne porte la version et les 12 premiers caractères de
l’identifiant : `MaterIA-Large v1.0.0 (d40ccc383cdf)` ou `MaterIA-Lite v1.0.0 (c817d3ad34dc)`.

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

### Le manifeste : à conserver avec vos résultats

Le fichier de résultats indique la version du modèle à chaque ligne et dans son
nom. Tout le reste de ce qui a déterminé vos chiffres se
trouve dans le manifeste, `<nom>.manifest.json`, que chaque exécution écrit dans le
dossier de sortie à côté des résultats. Trois versions :

| quoi | fixe | exemple |
|---|---|---|
| poids | le modèle, par son identifiant de poids complet et sa version publiée | `MaterIA-Large d40ccc383cdf…`, `v1.0.0` |
| table de correspondance | la matrice de matérialité SASB, que SASB révise lui-même | `sics-sasb-2026-08-10` |
| lanceur | ce programme | `1.0.0` |

et les réglages de l’exécution : la longueur maximale des phrases, l’appareil et le
matériel, la taille des lots, les versions de Python, PyTorch, CUDA et
Transformers, l’usage ou non de `--split-sentences`, l’origine des codes
sectoriels, les décomptes du résumé d’exécution, et ce qu’une répétition de
l’exécution demande (ci-dessous).

**Versez le dossier de sortie entier dans vos archives de recherche et dans tout
dossier de réplication**, et pas seulement le fichier de résultats. Un lecteur qui
dispose du dossier peut voir quel modèle publié et quelle table SASB ont produit
les scores, télécharger le même modèle par son DOI et relancer l’exécution avec les
mêmes réglages.

### Répéter une exécution

**La même version du modèle avec les mêmes réglages donne les mêmes scores, chiffre
pour chiffre.** Les réglages qui décident des derniers chiffres sont la taille des
lots et le type de processeur qui fait les calculs : une carte graphique (GPU) ou le
processeur principal de l’ordinateur (CPU). Donc :

1. Pour toute exécution dont vous publierez les résultats, choisissez vous-même la
   taille des lots : `--batch-size 32`. Sans cette option, MaterIA mesure une
   taille de lot sur chaque machine pour la vitesse, et deux machines peuvent en
   choisir des différentes.
2. **Utilisez la même taille de lot tout au long de votre recherche** : pour chaque
   fichier, chaque relance et chaque test de robustesse. Les scores d’exécutions
   faites avec une même taille de lot peuvent alors être comparés et regroupés sans
   aucune question sur les lots.
3. Répétez l’exécution avec la même version du modèle et le même `--batch-size`, sur
   le même type de processeur. (Si vous avez changé `--chunk-rows`, indiquez-le
   aussi.)

Le résumé d’exécution indique ce qu’une répétition demande, à la ligne
`to repeat exactly`, et le manifeste l’indique sous `repeat`, avec `"exact": true`
lorsque tous les scores de l’exécution peuvent être reproduits ainsi.

**Entre une carte graphique et un processeur, les scores concordent à la deuxième
décimale.** Une carte graphique calcule en demi-précision pour la vitesse, un
processeur en pleine précision, si bien que leurs derniers chiffres diffèrent. Nous
avons mesuré de combien, en évaluant des phrases de dépôts SEC selon les 26
catégories sur une carte graphique NVIDIA RTX 3070 et un processeur Intel Core
i7-10700 :

| comparaison | MaterIA-Lite (2 000 phrases) | MaterIA-Large (1 000 phrases) |
|---|---|---|
| mêmes réglages, relancé, sur l’un ou l’autre | identiques | identiques |
| carte graphique contre processeur, même taille de lot | au plus 0,0051 ; en moyenne 0,0002 | au plus 0,0026 ; en moyenne 0,0002 |
| sur une carte graphique, taille de lot 32 contre 64 | au plus 0,0037 | au plus 0,0027 |
| sur un processeur, taille de lot 32 contre 64 | au plus 0,0000003 | au plus 0,0000003 |

Ce sont les plus grandes différences mesurées sur les 26 scores de chaque phrase.
Les scores vont de 0 à 1 : la plus grande différence entre une carte graphique et un
processeur est donc d’environ un demi-centième. Nous avons mesuré un seul modèle de carte
graphique ; sur un autre modèle, attendez-vous à des différences du même ordre. Le
manifeste enregistre la carte graphique ou le processeur et les versions des
logiciels de chaque exécution.

**Si vous devez vraiment changer la taille des lots, évaluez sur le processeur.** Sur
un processeur, la taille des lots ne change presque rien (dernière ligne du
tableau) : au plus 0,0000003, ce qui ne peut modifier que la sixième et dernière
décimale écrite dans le fichier de résultats, et pour moins d’un score sur cent.
Pour une petite étude, c’est praticable avec les deux modèles : sur un processeur
de bureau (un Intel Core i7-10700), MaterIA-Large évalue environ 20 000 phrases
par heure et MaterIA-Lite environ 80 000. Ajoutez `--use-cpu`, qui fait passer
l’exécution par le processeur même sur un ordinateur doté d’une carte graphique :

```bash
materia-large mysentences.csv -o scored.csv --batch-size 32 --use-cpu
```

Évaluez tous les fichiers de l’étude de la même façon, afin que tous ses scores
viennent du processeur.

**Une exécution qui reprend sur un autre appareil.** Si une exécution est arrêtée
et que la même commande la reprend sur un autre appareil, par exemple commencée
avec `--use-cpu` et reprise sur la carte graphique, MaterIA garde les scores déjà
obtenus et évalue le reste sur le nouvel appareil. Il le signale au démarrage, et
le manifeste indique combien de phrases chaque appareil a évaluées (`repeat` →
`devices`) et marque l’exécution comme n’étant pas une répétition exacte. Le champ
`device` du manifeste indique d’où viennent les scores (`cuda`, `cpu` ou `mixed`) ;
`device_this_attempt` indique l’appareil de la dernière tentative. Pour
évaluer toutes les phrases sur un seul appareil, supprimez le dossier de travail
et recommencez.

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
pip install "MaterIA-SASB[parquet]"
materia-large calls.parquet -o calls_scored.parquet --text-column sentence
```

**Chaque phrase distincte est évaluée une seule fois.** Les phrases répétées
(« Thank you. », « Next question, please. ») reçoivent le score de leur première
occurrence : un fichier contenant beaucoup de répétitions s’exécute plus vite, et
une phrase répétée a toujours le même score. Le résumé d’exécution indique le
nombre de phrases distinctes.

**Une exécution interrompue reprend.** Pendant le travail, MaterIA enregistre sa
progression dans un dossier de travail toutes les 100 000 phrases. Ce dossier se
trouve à côté du dossier de sortie, et non dedans, de sorte que le dossier de sortie
ne contient que ce qui doit aller dans vos archives : avec MaterIA-Large,
`-o calls_scored.parquet` écrit ses résultats dans
`calls_scored_MaterIA-Large-v1.0.0/` et utilise
`calls_scored_MaterIA-Large-v1.0.0.work`. Relancez la même commande et il reprend à
la dernière sauvegarde. Le dossier de travail est supprimé une fois les résultats et
le manifeste écrits ; `--keep-work` le conserve. Placez-le ailleurs avec
`--work-dir` (sur une grappe de calcul, utilisez l’espace *scratch*), et changez
l’intervalle de sauvegarde avec `--chunk-rows`.

**Les scores sont conservés par phrase : vous pouvez donc modifier votre fichier
d’entrée entre deux tentatives.** Le dossier de travail contient les scores de
chaque phrase déjà évaluée, quelle que soit sa ligne. Si une exécution s’arrête et
que vous supprimez ensuite des lignes, corrigez une coquille ou ajoutez des lignes,
la même commande n’évalue que les phrases nouvelles et réutilise les autres. Une
exécution avec un autre modèle ou une autre version du modèle ne les réutilise pas :
elle s’arrête et le signale. Les scores conservés d’une tentative sur une version
antérieure du fichier ont été calculés dans d’autres lots ; sur une carte graphique,
ils peuvent donc différer d’une exécution neuve à la troisième décimale (section 8).
Pour une exécution dont vous publierez les résultats, évaluez la version finale de
votre fichier à partir d’un nouveau dossier de travail ; le résumé d’exécution
indique quand c’est le cas. Ne modifiez pas le fichier *pendant* qu’une exécution
le traite : MaterIA s’arrête s’il le constate, et la même commande reprend ensuite.

**N’ouvrez pas et ne modifiez pas les fichiers du dossier de travail.** Ce sont les
fichiers de travail de MaterIA, dont le nom se termine par `.materia...`, qu’aucun
autre programme n’ouvre ; le dossier contient un fichier
`README - do not edit.txt` qui le rappelle. Ils ne sont pas faits pour être lus :
pour voir les phrases, lancez `materia-split` sur votre fichier d’entrée, qui écrit
un tableur ordinaire. Si un fichier du dossier de travail est quand même modifié,
rien ne se passe mal : MaterIA vérifie chaque fichier par une somme de contrôle,
refait un fichier modifié à partir de votre fichier d’entrée et n’évalue de nouveau
que les phrases dont les scores se trouvaient dans un fichier modifié. Vous pouvez
toujours supprimer le dossier de travail entier quand aucune exécution ne l’utilise ;
l’exécution suivante repart alors du début.

**`--work-dir` doit désigner un dossier propre à MaterIA** : un dossier nouveau, un
dossier vide, ou le dossier de travail d’une tentative antérieure de la même
exécution. MaterIA refuse un dossier qui contient un autre fichier, et un dossier
qui est le dossier de sortie, le contient ou s’y trouve, car il supprime le dossier
de travail à la fin. Même alors, il ne supprime que les fichiers qu’il a lui-même
écrits, et il conserve un dossier vide que vous avez créé.
`--work-dir "$TMPDIR"` est refusé dès que `$TMPDIR` contient un fichier ;
`--work-dir "$TMPDIR/materia_work"` fonctionne toujours.

**Une seule exécution à la fois par dossier de sortie et par dossier de travail.**
Une exécution marque les deux comme occupés. Une deuxième exécution sur l’un ou
l’autre, par exemple la même tâche soumise deux fois, s’arrête avec un message
avant de rien modifier, et laisse la première tranquille. Une exécution seulement
mise en pause (Ctrl-Z) les conserve. Si une exécution a été tuée, la suivante
prend le relais et reprend :
- sur le même ordinateur, aussitôt ;
- dans une tâche Slurm que l’ordonnanceur a remise en file, aussitôt, sur quelque
  nœud qu’elle arrive ;
- sur un autre ordinateur sinon (y compris une tâche PBS, LSF ou SGE remise en
  file), après une attente d’au plus 90 secondes, pendant laquelle MaterIA vérifie
  que l’exécution tuée ne donne plus signe de vie.

Lancez MaterIA comme une seule tâche par travail (`#SBATCH --ntasks=1`, la valeur
par défaut). Un travail à plusieurs tâches (`--nodes=2`, `srun -n 2`) lance
MaterIA plusieurs fois en même temps ; les copies en trop s’arrêtent avec un
message qui le dit. Si MaterIA refuse un jour un dossier qu’aucune exécution
n’utilise, le message donne le nom du fichier de verrou ; supprimez ce fichier et
relancez.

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
    --work-dir "${SCRATCH:?SCRATCH is not set}/materia_work_calls" \
    --batch-size 32
```

`${SCRATCH:?...}` arrête la tâche si `$SCRATCH` n’est pas défini, avant que le
chemin ne devienne `/materia_work_calls`. Donnez à chaque tâche son propre dossier
de travail.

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

MaterIA n’écrit rien en dehors de son propre dossier, de votre dossier de sortie et
du dossier de travail. Après `pip install`, son propre dossier est `materia_core`,
dans le répertoire site-packages de Python. Si ce dossier est en lecture seule,
MaterIA ne conserve pas le journal et refait la mesure à chaque grosse
exécution ; définissez `MATERIA_CALIBRATION_LOG=/un/fichier.json` pour le
conserver ailleurs. MaterIA ne remplace jamais un `calibration.json` qu’il n’a
pas écrit. Si son propre journal est endommagé (par exemple vide après un
plantage), MaterIA garde le fichier endommagé sous le nom
`calibration.json.damaged-<date>` et commence un nouveau journal.
Donnez à `MATERIA_CALIBRATION_LOG` un fichier `.json` réservé à MaterIA : si le
fichier contient autre chose, comme vos propres réglages ou l’affichage de
l’exécution, MaterIA ne touche pas au fichier et ne conserve pas le journal.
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
| `MaterIA-Large runs on a GPU with at least 4 GB of memory` | ajoutez `--use-cpu` pour le faire tourner sur le processeur, ou utilisez `materia-lite` — section 7 |
| `The GPU ran out of memory` | MaterIA a déjà réduit ses lots à une phrase : fermez les autres programmes qui utilisent la carte graphique et relancez, ajoutez `--use-cpu`, ou (avec `materia-large`) utilisez `materia-lite` |
| `Reading Excel files needs one extra package` | `pip install openpyxl`, ou enregistrez au format CSV |
| `The output folder ... already holds other files` | donnez à cette exécution son propre nom `-o`, ou sortez ces fichiers du dossier — section 2 |
| `... is inside the output folder` | votre fichier d’entrée serait remplacé par les résultats : choisissez un autre nom `-o` |
| `The work folder ... holds the scores of another model` | le dossier de travail appartient à une exécution avec une autre version du modèle : donnez à cette exécution son propre `-o` ou `--work-dir` |
| `The work folder ... already holds files that MaterIA did not write` | donnez à `--work-dir` un nouveau dossier, p. ex. `<ce dossier>/materia_work` — section 9 |
| `Another MaterIA run is using the work folder` ou `... is writing its results to` | la même tâche tourne déjà : attendez, ou donnez à cette exécution son propre `-o` ou `--work-dir` |
| `I cannot write in the folder` | vous n’avez pas le droit d’écrire dans le dossier de `-o` ou de `--work-dir`, ou le disque ou le quota est plein ; le message dit lequel |
| `... was changed while it was being scored` | ne touchez pas au fichier d’entrée pendant une exécution, et relancez la même commande ; les phrases déjà évaluées sont conservées |
| `Writing the results failed` | libérez de l’espace disque et relancez la même commande ; rien n’est évalué deux fois |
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
  workfolder.py    le dossier de travail : propriété, verrou, suppression de ses seuls fichiers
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

## 12. Citation

Si vous utilisez MaterIA dans vos travaux, merci de citer l’article :

> Ma, Lin and Schiehll, Eduardo, MaterIA: A Fine-tuned Language Model for Measuring
> Sentence-level Relevance to SASB Categories (November 16, 2026). Available at
> SSRN: https://ssrn.com/abstract=7714298 or http://dx.doi.org/10.2139/ssrn.7714298

```bibtex
@misc{ma2026materia,
  author       = {Ma, Lin and Schiehll, Eduardo},
  title        = {{MaterIA}: A Fine-tuned Language Model for Measuring Sentence-level
                  Relevance to {SASB} Categories},
  year         = {2026},
  month        = nov,
  note         = {Available at SSRN: https://ssrn.com/abstract=7714298},
  doi          = {10.2139/ssrn.7714298},
  url          = {https://ssrn.com/abstract=7714298}
}
```

Merci de citer aussi le DOI de la version du modèle que vous avez utilisée
(section 8), afin que les lecteurs sachent quels poids ont produit vos scores.
