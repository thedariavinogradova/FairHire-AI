# Research plan (draft, no empirical claims)

## Introduction
Gender-coded recruitment language can shape perceived belonging and job appeal. Detecting such language reliably is difficult when the same word has different functions in different contexts. We ask whether context-sensitive models and class-sensitive training improve detection of implicit gender-coded language without sacrificing explicit-category performance.

## Related work
Gaucher, Friesen & Kay (2011), https://doi.org/10.1037/a0022530 — empirical motivation for studying gender-coded language; not a token classification benchmark.
Frissen, Adebayo & Nanda (2023), https://doi.org/10.1007/s00146-022-01574-0 — linguistic features and embeddings with conventional classifiers on EMSCAD-derived annotations; Random Forest with FastText was strongest in their protocol. Not directly comparable with JABD v2 scores.
Mihaljević et al. (2022), https://doi.org/10.1371/journal.pone.0274312 — substantial disagreements among four inclusive writing tools on German ads.
JABD v2.0, https://doi.org/10.5281/zenodo.21828061 — tokenized corpus and human-reviewed BIO labels. Reference ALBERT model card reports token micro-F1 59.27% across bias categories on an earlier split; implicit feminine/masculine F1 55.68%/51.69%. The accompanying paper's publication status is not independently verified. These scores are context, not a directly comparable target.

## Data and methods
Use canonical job-disjoint v2 splits, five gender classes; non-gender labels become O. Audit duplicate sentences across ads, class distribution and annotation provenance. Fit dictionary and logistic regression baselines; train ALBERT and DeBERTa-v3-small using first-subtoken supervision, identical validation selection and evaluation at original token level. Compare unweighted cross entropy with capped inverse-square-root class weights normalized to mean 1 (computed from train only); select weighting and hyperparameters using validation only. Report macro-F1 and implicit macro-F1, token micro-F1, per-class results, exact span F1. Analyze false positives and false negatives. Report mean/std over 3 neural seeds and paired advertisement-level bootstrap confidence intervals if practical. Freeze test protocol before evaluation. No claim of SotA without comparable independent results.

## Limitations
Corpus is historical, English only, lemmatized and lowercased; annotation may reflect cultural assumptions and disagreement. Gender-coded wording is not necessarily unlawful discrimination. Do not infer identity or use model for applicant screening. A small independent contemporary human-annotated challenge set is optional; keep separate and document annotation agreement and permission.

## Results
Pending real-data runs. Never insert invented metrics. Overleaf course template was not accessible during preparation; transfer this outline after checking the actual template.
