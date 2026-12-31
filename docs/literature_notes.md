> **Superseded** by [literature_review/literature_review.md](literature_review/literature_review.md). Kept for the label audit.

# Literature notes (start of Phase 1)

Based on search results and abstracts, **not full-text reading**. Check every entry against the paper before citing it.

| Work | Relevant point | Link |
|---|---|---|
| Reyna et al., PhysioNet Challenge 2025 overview (arXiv 2510.02202) | Task, data and TPR@5% metric; large weakly labelled plus small strongly labelled sets | https://arxiv.org/abs/2510.02202 |
| Jidling et al. 2023, Chagas screening with a deep network | Self-reported labels limit performance; external AUC 0.68 (REDS-II) and 0.59 (ELSA-Brasil) | https://pubmed.ncbi.nlm.nih.gov/37399207/ |
| arXiv 2604.09782 (2026) | Biomarker pretraining, then CODE-15% and SaMi-Trop; Challenge score 0.269 on the hidden test set, 5th | https://arxiv.org/abs/2604.09782 |
| **Wen & Kang 2026, Physiol Meas 47(9)**: Reliability-aware hierarchical learning for Chagas screening | Supervision calibrated by label provenance; Challenge score 0.163. **Same core idea as our provisional title** | https://doi.org/10.1088/1361-6579/ae98e0 |
| Reyna et al. 2026, Physiol Meas 47(10):105010 | Published Challenge results paper; five Brazilian databases, more than 360,000 ECGs | https://doi.org/10.1088/1361-6579/aead44 |
| Zhu et al. 2026, Physiol Meas | Spatio-temporal masked autoencoder (title and record checked only) | https://doi.org/10.1088/1361-6579/aebcbf |
| Im et al. 2026, Physiol Meas | Cross-attention with interpretable features (title and record checked only) | https://doi.org/10.1088/1361-6579/ae8b72 |
| Patidar 2026, Physiol Meas | Wavelet scattering and RUSBoost (title and record checked only) | https://doi.org/10.1088/1361-6579/ae4b82 |
| CinC 2025, no. 81 | Ensemble predictions give confidence scores to noisy CODE-15% samples | https://cinc.org/2025/Program/accepted/81.html |
| CinC 2025, no. 91 | Label-source coupling as main concern; adversarial training; CODE-15% excluded | https://cinc.org/2025/Program/accepted/91_Preprint.pdf |
| CinC 2025, no. 179 | Warns that zero padding can be learned as a Chagas cue | https://cinc.org/2025/Program/accepted/179_Preprint.pdf |

## Consequence for the title
Reliability-aware supervision (Wen & Kang 2026), confidence weighting and source-dependent soft labels are **already
published**. The provisional title must change: "label-reliability-aware" is not a novel claim. Directions still to be checked against the full literature:

1. Whether reliability weights carry real information, tested with a shuffled-weight control.
2. How much of a SaMi-Trop gain is explained by recognising the data source.
3. Whether a light feature model matches deep models at 5% screening capacity.

## Label audit of the full CODE-15% metadata (executed)
345,779 recordings and 233,770 patients, equal to the published counts. The official label file covers 343,424 recordings;
2,355 have no label, of which 1,529 are in parts 16 and 17. There are 6,561 positive recordings.

**1,825 of the 4,444 patients with any positive label also have a negative label on another ECG.**

| Group | Recordings | Mean age | RBBB | AF | Normal ECG |
|---|---|---|---|---|---|
| Positive, consistent patient | 3,600 | 58.7 | 20.4% | 5.1% | 16.6% |
| Positive, contradictory patient | 2,961 | 62.5 | 19.5% | 7.5% | 15.8% |
| **Negative, contradictory patient** | 3,670 | 64.0 | **17.1%** | 7.0% | 16.1% |
| Negative, consistent patient | 333,193 | 52.9 | 2.3% | 1.9% | 39.8% |

Negatives of contradictory patients resemble positives, which suggests many are missed positives (infection acquired between
two ECGs could explain some). Averaging labels per patient is already used in arXiv 2604.09782. This audit itself, and
evaluating against patient-level instead of recording-level labels, may be a contribution; still to be checked.
