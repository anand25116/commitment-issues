# Commitment Issues

Reads a git commit message and labels the kind of change: **fix**, **feat**, **docs**, **test**, **refactor** or **chore**.

This started as our Rutgers CS533 (NLP) project, where we compared TF-IDF with a fine-tuned CodeBERT on CommitBench. This repo rebuilds that pipeline so anyone can rerun it from the public dataset. It also adds a model that reads which files a commit changed, a confidence threshold that lets the model skip commits it isn't sure about, and a test on fresh commits from 2025 and 2026.

**Project page with a live in-browser demo:** https://anand25116.github.io/projects/commitment-issues/

## Results

All rows use the same 12,454 test commits.

| Model | Source | Accuracy | Macro F1 |
|---|---|---:|---:|
| TF-IDF + logistic regression (baseline) | report, reproduced here | 53.1% | 0.460 |
| CodeBERT + inverse class frequency weights | report | 58.6% | 0.513 |
| TF-IDF, words + characters, balanced | rebuild | 61.0% | 0.517 |
| Message + changed files, balanced | rebuild | 68.5% | 0.601 |
| CodeBERT, fine-tuned for 3 epochs | report | 70.2% | 0.560 |
| **Message + changed files** | rebuild | **73.7%** | 0.597 |

The file-path model is a logistic regression over three TF-IDF blocks: words in the message, character 2-5 grams in the message, and words in the changed file paths. It trains on a laptop CPU in about a minute.

**Abstaining.** If the model only answers the 60% of commits it is most confident about, accuracy on those commits is 87%.

**Fresh commits.** I took 17,933 commits written in 2025-26 that follow the Conventional Commits format, from 8 repos: Angular, Prisma, NestJS, Vite, SvelteKit, Astro, Vue and vscode-eslint. Accuracy falls to 43-46%. In these repos the labels mean different things (Angular's `docs(docs-infra):` is code for the docs site). Refactors also get described like fixes, and the class mix is different. The balanced model holds up best on macro F1 (0.41). See the project page for the full breakdown.

## Reproduce

```bash
pip install -r requirements.txt
make train      # downloads CommitBench (~1.5 GB), rebuilds the splits, trains, writes reports/
make wild       # clones the 8 repos (blobless) and runs the fresh-commit test
```

`src/prepare.py` matches the original notebook's filtering exactly. Train comes out at 60,310 rows and test at 12,454, the same as the notebook. The validation threshold wasn't shown in the notebook. Any value from 1 to 100 reproduces its 12,664 rows.

| Path | What it is |
|---|---|
| `src/prepare.py` | Labels commits from their `type:` prefix, then cleans the text and strips the prefix. |
| `src/train.py` | Baseline and upgraded models, the confusion matrices, the abstain curve, and the compact browser model. |
| `src/mine_wild.py`, `scripts/mine.sh` | Builds the fresh-commit test set. |
| `src/evaluate_extra.py` | Fresh-commit evaluation and accuracy by original prefix. |
| `reports/` | All metrics as JSON. |
| `models/web_model.json` | Quantised weights the project page runs in JavaScript. It matches the Python predictions 99.8% of the time. |
| `original/` | The course notebook and report. |

## Notes

- The CodeBERT checkpoints from the course project were never published, so CodeBERT numbers come from the report.
- Labels are whatever prefix the developer typed, so some of them are wrong. That noise puts a ceiling on every model.
- CommitBench splits by commit, not by repository. On the 897 test commits from repositories that never appear in training, the file-path model scores 77.6%. That doesn't suggest repository overlap is inflating the numbers.

## Credits

The original project was by Ethan Nguyen, Santanu Agarwal and Anand Patel (Rutgers CS533). The original repo is [ethxng/Transformed-based-Git-Commit-Classification](https://github.com/ethxng/Transformed-based-Git-Commit-Classification). The data is [CommitBench](https://huggingface.co/datasets/Maxscha/commitbench) (Schall, Czinczoll and de Melo, 2024).
