# Pilot run on real data (not the final experiment)
CODE-15% parts 0, 1 and 17 (44,610 usable recordings, 41,455 patients) and SaMi-Trop (1,610 usable of 1,631). CPU only,
width 16, at most 8 epochs, 2 seeds for the main deep models and 1 for the others. Numbers are in `results.md`.

- The test split has only 175 positives, so intervals are wide.
- These test patients are also in the test split of the full run. Do not tune anything on these test results.
- Reliability weighting did not help: PR-AUC was lower than plain BCE and no better than shuffled weights.
- Acquisition descriptors alone predict the CODE-15% label (cross-validated AUC 0.73). Some of them, such as total amplitude,
  also reflect physiology, so this is a warning sign and not proof of a shortcut.
