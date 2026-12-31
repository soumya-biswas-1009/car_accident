# ECG-based Chagas risk prioritisation (CODE-15% and SaMi-Trop)

**Experimental research screening code. Not a medical diagnostic system.**

## Run on Kaggle
1. Import `kaggle/chagas_ecg_kaggle.ipynb`. It is self-contained. Turn Internet on.
2. Run with `MODE = "synthetic"` (software test), then `"subset"` (2 of 18 CODE-15% parts), then `"full"`.
3. Use *Save & Run All*. Start with accelerator None: downloading and the feature models do not use a GPU.
4. The run stops itself after 10.5 h. If it ends with `INCOMPLETE`, turn its output into a Kaggle Dataset, attach it and
   save a new version. Turn the GPU on when only deep models are missing.

Main output: `chagas/results.md`, plus `audit/`, `tables/`, `figures/`, `models/` and `predictions/`.

## Run locally
    pip install -r requirements.txt
    python -m chagas_ecg.run --synthetic            # software test
    python -m chagas_ecg.run --parts 0 1            # downloads from Zenodo
    python -m pytest tests
    python tools/build_notebook.py                  # after changing chagas_ecg/

## Design decisions
| Risk | What the code does |
|---|---|
| Patient leakage | Split and fold are hashes of the patient id; exact duplicate signals are excluded and logged |
| Padding or length as a shortcut | Padding removed, same central 5 s window for every record (7 s would exclude 5.3% of SaMi-Trop but 1.0% of CODE-15% part 17) |
| Mains noise as a shortcut | 0.5-40 Hz band-pass by default; the unfiltered variant is an ablation |
| Dataset identity learned instead of disease | Primary models train on CODE-15% only; a source probe measures how recognisable the datasets are |
| Weak CODE-15% labels | Results are described as agreement with self-reported labels |
| SaMi-Trop has no negatives | Only capture rates are reported, never specificity or AUC |
| Optimistic model choice | Tuning, early stopping, calibration, thresholds and model choice never use the test split |

**Experiments.** A: CODE-15% training and test. B: frozen models and thresholds on SaMi-Trop. C: half of SaMi-Trop assists
training, the other half is evaluated.

**Candidate method.** Each self-reported label gets a weight from out-of-fold scores of a feature model. It counts as
supported only if it beats both plain BCE *and* the same weights shuffled within each class, after Holm correction.

## Limitations
- SaMi-Trop publishes no patient id, so each exam is treated as one patient.
- SaMi-Trop patients have Chagas cardiomyopathy; capture there does not transfer to early or silent infection.
- QRS width is a slope-based estimate. PR and QT are left out because their extraction was not validated.
- The signal unit follows the official Challenge scripts (mV).

## Status
Done: pipeline, tests, notebook, literature notes (`docs/literature_notes.md`), pilot on 3 of 18 CODE-15% parts
(`docs/pilot_results/`). The candidate method was **not supported** in the pilot.
Not done: the full run on all parts, the full 25-40 paper review, final title, demo app, thesis, paper, slides, viva questions.

## Literature review

- [Review and research gap analysis](docs/literature_review/literature_review.md) ([PDF](docs/pdf/literature_review.pdf))
- [Full matrix, 40 works (CSV)](docs/literature_review/literature_matrix.csv)

Rebuild: `pip install markdown && python tools/build_literature_review.py`
