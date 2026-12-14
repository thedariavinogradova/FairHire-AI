# FairHire AI
**Beyond Keywords: Context-Aware Detection of Explicit and Implicit Gender Bias in Job Advertisements**

Research project on English job advertisement wording. Seven systems were evaluated on the same JABD v2.0 partitions. This is a research-only aid for human review of text, not a hiring decision system or legal discrimination detector.

## Results

| Model | Validation macro-F1 | Test macro-F1 | Test implicit F1 | Test span F1 |
|---|---:|---:|---:|---:|
| DeBERTa-v3 | **70.47** | **67.08** | **53.34** | **59.74** |
| FairHire v1 | 70.26 | 66.96 | 52.88 | 59.05 |
| FairHire v2 | 70.03 | 67.05 | 53.25 | 59.47 |
| Train Lexicon | 69.56 | 66.43 | 53.05 | 59.12 |
| ALBERT | 69.47 | 65.96 | 50.21 | 57.60 |
| Context LogReg | 69.47 | 65.18 | 49.20 | 56.89 |
| Balanced LogReg | 8.73 | 9.14 | 13.82 | 6.22 |

Scores are percentages. DeBERTa was selected on validation. Capped loss weighting did not improve macro-F1; v1 increased recall at a precision cost. No global SotA claim: the original JABD model-card experiment uses a different split and 12 categories. One seed only.

## Repository structure
- `src/`: data checks, baselines, transformer fine-tuning, capped-weight variants, test evaluation, optional local error-analysis and demo scripts.
- `results/`: aggregate experimental results.
- `tests/`: baseline unit tests.

## Reproduction
Run from the repository root in Python (original runs used Colab Python 3.13 and Tesla T4). Read the [JABD license](https://github.com/marcelomendoza/jabd/blob/main/LICENSE) before using its data or derived models. Do not redistribute raw data or private examples. No data or weights are bundled.

```bash
pip install -r requirements.txt
git clone https://github.com/marcelomendoza/jabd.git upstream/jabd
git -C upstream/jabd checkout d61461f769217332438f0d3d8fd1933584ee5fe4
python upstream/jabd/scripts/make_splits.py --full --out splits
python src/audit.py
python -m unittest discover -s tests -v
python src/baseline.py --out results/validation.json
```

Expected phrase counts: 12,048 / 1,498 / 1,414. Other bias classes map to O for this restricted task. The original source is already lemmatized/lowercased; raw-text performance is not established.

For neural runs use a CUDA-compatible PyTorch build (original `2.14.1+cu130`) and an isolated environment with `requirements-neural.txt`. The final archived environment used Transformers 4.57.1 and Protobuf 7.37.0. ALBERT originally used Transformers 5.24.1 with the warmup-steps compatibility patch; the final script uses `warmup_ratio=0.1`. Exact ALBERT scheduler behavior was not logged; a rerun under the final environment is not an exact reproduction of that historical run. Use a separate output directory or back up archived results before rerunning.

```bash
python src/train_transformer.py --model albert/albert-base-v2 --name albert --epochs 3 --batch-size 16
python src/train_transformer.py --model microsoft/deberta-v3-base --name deberta --epochs 3 --batch-size 8
python src/train_fairhire.py --model microsoft/deberta-v3-base --name fairhire --epochs 3 --batch-size 8
python src/train_fairhire_v2.py --model microsoft/deberta-v3-base --name fairhire_v2 --epochs 3 --batch-size 8
```

The DeBERTa revision recorded in all three training runs is `8ccc9b6f36199bec6961081d44eb72fb3f7353f3`; the archived scripts request the model by name, so verify this revision before exact reproduction. Best checkpoints are selected on validation macro-F1. Only after freezing choices:

```bash
python src/baseline.py --evaluate test --out results/baseline_test.json
python src/evaluate_test.py
```

Metrics: token macro/micro F1 over five gender classes (BIO collapsed, O excluded from averaging but counted in errors); implicit macro-F1 over the two coded classes; typed exact-span micro-F1.

## Optional local analysis and demo
Both scripts were run successfully in Colab with the restored ALBERT checkpoint (14 December 2026). DeBERTa remains the validation-selected model; its qualitative examples were not reviewed. Checkpoints and split data are not bundled. Do not use test errors to tune the reported experiment.

```bash
python src/error_analysis.py --checkpoint models/albert/best --output private/albert_error_examples.csv
python -c "import sys; sys.path.insert(0, 'src'); from pathlib import Path; from demo import render; Path('private').mkdir(exist_ok=True); Path('private/demo.html').write_text(render('we seek an ambitious man to lead the team . he will support new employees .'.split(), checkpoint='models/albert/best'), encoding='utf-8')"
```

In Colab: `from IPython.display import HTML, display; display(HTML(filename='private/demo.html'))`. The demo expects whitespace-separated lowercased/lemmatized English tokens. It is not a validated raw-text pipeline. Keep `private/` out of GitHub.

## Data, references and limitations
JABD v2.0: https://doi.org/10.5281/zenodo.21828061 — Bórquez, Mendoza, Lavagnino and Valdés. Upstream code: https://github.com/marcelomendoza/jabd. Prior model: https://huggingface.co/mborquez/albert-base-v2-jabd-bias-ner. Do not use the system to screen, rank, score or reject people. An unflagged word is not proof of neutrality. The annotation scheme and historical domain limit generalization.

## Report and figures
The editable report draft is in [report/main.tex](report/main.tex); the initial research plan is archived separately and is not the final protocol. The recorded aggregate tables are in [results/](results/), and the neural training settings extracted from the archived validation logs are in [training_config.json](results/training_config.json). See [ALBERT follow-up](results/albert_followup.md) for the later demo and error analysis. The draft predates that follow-up and still requires author, affiliation, repository URL and course-template verification.

Original binary figures, compiled PDF, full run logs and environment snapshot are retained in the separate local submission archive. To regenerate all six PNG figures from the recorded data without training models:

```bash
pip install matplotlib pandas
python report/make_figures.py
cd report
pdflatex main.tex
pdflatex main.tex
```
The regenerated figures need not be byte-identical to the original Colab graphics. The repository stays research-only; do not commit private contexts, data or model weights.
