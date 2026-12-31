# Literature notes (start of Phase 1)

Based on search results and abstracts, **not full-text reading**. Check every entry against the paper before citing it.

| Work | Relevant point | Link |
|---|---|---|
| Reyna et al., PhysioNet Challenge 2025 overview (arXiv 2510.02202) | Task, data and TPR@5% metric; large weakly labelled plus small strongly labelled sets | https://arxiv.org/abs/2510.02202 |
| Jidling et al. 2023, Chagas screening with a deep network | Self-reported labels limit performance; external AUC 0.68 (REDS-II) and 0.59 (ELSA-Brasil) | https://pubmed.ncbi.nlm.nih.gov/37399207/ |
| arXiv 2604.09782 (2026) | Biomarker pretraining, then CODE-15% and SaMi-Trop; Challenge score 0.269 on the hidden test set, 5th | https://arxiv.org/abs/2604.09782 |
| CinC 2025, no. 81 | Ensemble predictions give confidence scores to noisy CODE-15% samples | https://cinc.org/2025/Program/accepted/81.html |
| CinC 2025, no. 91 | Label-source coupling as main concern; adversarial training; CODE-15% excluded | https://cinc.org/2025/Program/accepted/91_Preprint.pdf |
| CinC 2025, no. 179 | Warns that zero padding can be learned as a Chagas cue | https://cinc.org/2025/Program/accepted/179_Preprint.pdf |

## Consequence for the title
Confidence weighting and source-dependent soft labels for CODE-15% are **already published**. "Label-reliability-aware" is
therefore not a novel claim by itself. Directions still to be checked against the full literature:

1. Whether reliability weights carry real information, tested with a shuffled-weight control.
2. How much of a SaMi-Trop gain is explained by recognising the data source.
3. Whether a light feature model matches deep models at 5% screening capacity.
