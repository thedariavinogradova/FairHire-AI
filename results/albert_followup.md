# ALBERT follow-up evaluation and demonstration

On 14 December 2026, the restored ALBERT checkpoint was used in Colab to run `src/error_analysis.py --checkpoint models/albert/best --output private/albert_error_examples.csv` on the existing test split. The counts in `albert_error_counts.csv` are transcribed from the successful console output, not recomputed in this packaging environment. BIO prefixes are collapsed.

| Error type | Tokens | Share of errors |
|---|---:|---:|
| Missed | 1561 | 77.3% |
| Spurious | 426 | 21.1% |
| Wrong category | 32 | 1.6% |
| Total | 2019 | 100% |

Of the 1561 missed tokens, 1469 (94.1%) were from the two implicit categories. This absolute count also reflects class prevalence. The script saved 67 examples for private contextual review; those contexts are not included and have not yet been manually assessed. Counts reflect disagreement with the annotation scheme, not proof of actual discrimination. No test-based tuning was performed. The aggregate counts reproduce the archived ALBERT test micro-precision (1142/1600) and micro-recall (1142/2735), providing a consistency check.

## Demonstration

A synthetic preprocessed English example was run with the restored ALBERT checkpoint. Observed output (as supplied from Colab):

```text
we seek an ambitious [Masculine Coded] man [Explicit Marking of Sex] to lead [Masculine Coded] the team . he [Generic He] will support [Feminine Coded] new employees .
```

This confirms a working example, not general raw-text validity. Flags are suggestions for human review, not legal determinations or candidate scores. Unmarked tokens are not certified neutral. DeBERTa remains the validation-selected model; ALBERT was used for this follow-up because its checkpoint was restored.
