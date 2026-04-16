# QC gates et budget compute

## QC gates — récapitulatif par module

Chaque module a ses propres QC gates qui doivent tous passer avant de poursuivre. Les gates **durs** lèvent une exception ; les gates **souples** loguent un warning et rendent les métriques accessibles pour décision manuelle.

### Module 00 — Manifest
| Gate | Type | Seuil | Justification |
|---|---|---|---|
| Unicité slide_id | dur | 0 doublon | Sans cela, fuite de données |
| Existence fichiers | dur | 100% | Un path mort casse tout en aval |
| Taille fichier > 0 | dur | 0 | Détecte les downloads corrompus |
| DX ratio | souple | >70% | Les slides gelés ont une morpho dégradée |
| Coverage stage_uicc | souple | >60% | Nécessaire pour stratification |

### Module 01 — Labels
| Gate | Type | Seuil | Justification |
|---|---|---|---|
| n_nontumor >= 10 | dur | 10 | m2sd instable avec moins |
| Prévalence GEC+ | souple | 20-90% | Hors gamme attendue 35-70% de la thèse |
| Coverage patients tumoraux | souple | >50% | Sans cela, trop peu de training data |
| Cohérence score = Σ gènes | dur | exact | Invariant logique |
| `gec_score == sum(gene_on)` invariant (xlsx) | dur | exact | Incohérence xlsx → data corruption (gate du converter `iab_xlsx`) |
| `prognosis_group` cohérence (xlsx) | dur | exact | Audit croisé de la source — détecte un mauvais export ectopy |
| Coverage survie (si `iab_xlsx`) | souple | >90% | `os_months` / `os_censor` doivent être quasi-complets |

### Module 02 — Préproc WSI
| Gate | Type | Seuil | Justification |
|---|---|---|---|
| n_tiles par slide | souple | >=100 | Slides trop petites → représentation pauvre |
| Blur score médian | souple | >50 (Laplacien) | Tuiles floues confondent le modèle |
| MPP native documenté | souple | - | Homogénéité inter-slides |
| Tissue fraction tuile | dur | >=50% | Définit "keep=True" |

### Module 03 — Features
| Gate | Type | Seuil | Justification |
|---|---|---|---|
| NaN/Inf embeddings | dur | 0 | Casse le training |
| L2 norm médiane | dur | >1e-3 | Détecte collapse du modèle |
| Déterminisme (MD5 1er embedding) | souple | égal entre runs | Reproductibilité |
| Throughput tiles/s | souple | >50 (A6000) | Indicateur problème GPU |

### Module 03.5 — Correction de batch (ComBat)
| Gate | Type | Seuil | Justification |
|---|---|---|---|
| `tissue_source_site` présent dans manifest | dur | 100% | Impossible sans l'étiquette batch |
| Existence features/{slide}.h5 | dur | 100% | Entrée manquante = pipeline cassée |
| NaN/Inf post-correction | dur | 0 | ComBat instable si variance dégénérée |
| Dim embedding / n_tiles par slide préservés | dur | exact | Contrat I/O module 03 |
| AUC TSS pré-correction | souple | >0.65 | Sinon pas d'effet batch à corriger |
| Baisse AUC TSS post-correction | souple | ≥0.10 | ComBat doit neutraliser l'essentiel du signal site |

L'audit complet (macro OvR AUC par fold, distribution des TSS, nombre de tuiles par batch) est loggué dans `{paths.logs}/03_5_batch_audit.json`. Reporter pré/post AUC en supplément de tout papier basé sur TCGA.

### Module 04 — Splits
| Gate | Type | Seuil | Justification |
|---|---|---|---|
| Pas de fuite patient | dur | 0 | Sans cela, perf gonflée |
| Équilibre taille folds | souple | CV<15% | Stabilité cross-fold |
| Préservation prévalence GEC+ | souple | delta<8pp | Stratification fonctionne |

### Module 05 — Training
| Gate | Type | Seuil | Justification |
|---|---|---|---|
| NaN batches | souple | <5% | Instabilité numérique |
| Convergence val AUC | souple | >0.55 | Sanity check (aléatoire = 0.50) |
| Attention entropy | souple | log(N)/2 < ent < log(N) | Collapse ou plat = pas d'info |
| GPU peak memory | informatif | - | Budget compute |

### Module 06 — Évaluation
| Gate | Type | Seuil | Justification |
|---|---|---|---|
| Cross-fold CV de l'AUC | souple | <0.10 | Stabilité du modèle |
| AUC CI ne contient pas 0.5 | dur (publication) | - | Signal significatif |
| Calibration Brier | informatif | <0.25 | Qualité probabiliste |

## Budget compute

### Par module, estimation sur 400 slides

| Module | A6000 (48 GB) | H100 (80 GB) | Goulot |
|---|---|---|---|
| 00 Manifest | <1 min | <1 min | I/O disque |
| 01 Labels (mock) | <10 sec | <10 sec | CPU |
| 01 Labels (m2sd) | ~30 sec | ~30 sec | pandas I/O |
| 02 Préproc WSI | ~3h (30s/slide) | ~3h | CPU-bound, pas de gain GPU |
| 03 Features UNI2-h | ~12h (10min/slide) | ~4h (3min/slide) | GPU, batch=128 |
| 03.5 ComBat + audit TSS | ~5 min | ~5 min | CPU, dominé par I/O HDF5 |
| 04 Splits | <5 sec | <5 sec | CPU |
| 05 Training (1 model × 1 fold) | ~1.5h | ~40 min | GPU, overfit sur petite cohorte |
| 05 Training total (3 × 5 folds) | ~22h | ~10h | - |
| 06 Évaluation | ~5 min | ~5 min | CPU, bootstrap |
| **Total pipeline complet** | **~37h** | **~17h** | Feature extraction et training |

### Recommandations pratiques

- **Démarrage** (labels mock, 10 slides) : ~20 min sur A6000, permet de valider l'infra de bout en bout avant de scale
- **Itération modèle** : une fois les features extraites (`features/` disk cache), relancer uniquement `scripts/05_train.py` — ~1.5h par fold × model sur A6000
- **Scale out** : l'étape 03 parallélise trivialement (GNU parallel, un process par GPU) ; utile si on passe à la cohorte CHUGA + TCGA combinée
- **Mémoire GPU** : le module 05 peut exploser sur les très grandes slides (>20k tuiles). Mitigation : `max_tiles=5000` dans le dataset (random subsampling par epoch, équivaut à une augmentation)
- **Stockage disque** : ~400 GB pour les WSIs TCGA-COAD, ~30 GB pour les features H5, ~5 GB pour les modèles + logs → prévoir ~500 GB de marge

### Points de contrôle (checkpointing)

Le pipeline est idempotent à deux niveaux :
1. Chaque script a un flag `--skip-existing` ou vérifie l'existence des outputs
2. Les features sont mises en cache par slide ; relancer le module 03 sur une slide qui a déjà son `.h5` est instantané

Cela permet de reprendre sans coût après un crash GPU, une déconnexion SSH, ou une modification de config qui ne touche que les étapes aval.
