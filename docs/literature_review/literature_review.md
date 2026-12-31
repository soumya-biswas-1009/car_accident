# Literature Review and Research Gap Analysis
ECG-based Chagas screening with CODE-15% and SaMi-Trop. 40 works.

## 1. Scope and method
PubMed was searched by topic (2020-2026, with older dataset and method papers), followed by the Computing in Cardiology (CinC) 2025 archive and arXiv. All 50 Chagas papers found in the CinC 2025 archive were also scanned by keyword for methods that treat positive and negative labels differently. Forty works were selected for relevance to this project; this is a structured review, not a systematic one.

How each work was read: 2 in full, 12 through key passages of the full text, 24 through the abstract, and 2 through the bibliographic record only (well-known methods). **Read a paper in full before citing a detail from it in the thesis.** IEEE Xplore, ScienceDirect and Google Scholar were not searched directly.

## 2. What the literature shows
**Internal scores are much higher than external scores.** Teams scored 0.40-0.82 on their own splits but 0.14-0.32 on the hidden test set [8, 6, 11, 12, 14]. The best entry reached 0.468 on REDS-II and only 0.125 on ELSA-Brasil [1].

**Label uncertainty has been treated in many ways.** Published approaches include provenance-based reliability [4, 5], soft labels from patient history [6, 7], soft labels from ECG findings [6, 14], confidence filtering [15] and semi-supervised learning [12].

**The two kinds of label error differ.** In a prospective study in the same telehealth network, serology confirmed 89.3% of self-reported cases, while 47.6% of confirmed cases had not reported the disease [2]. If those rates held in CODE-15%, about 700 of its 6,561 positive labels would be wrong (11%), and about 5,300 of its 336,863 negative labels would hide an infection (1.6%). This is our illustration, not a measurement: the study sample was enriched for people flagged by the model.

**Shortcuts between datasets are established.** Mains noise and other acquisition traits identify the source dataset [1, 10], and a foundation model used PTB-XL identity as a cue [9].

**Deep learning is not always needed.** A study with 2.3 million ECGs found no meaningful gain for diagnosis over engineered features [40].

## 3. What this means for our earlier ideas
| Idea | Verdict | Reason |
|---|---|---|
| Label-reliability-aware learning (original title) | Not novel | Published in 2025 and 2026 [5, 4] |
| Counting patients with contradictory labels | Not novel | The same 1,825 patients are reported in [7] |
| Averaging labels within a patient | Not novel | [7, 6] |
| Showing that datasets can be recognised | Not novel | [1, 10, 9] |
| Comparing the ECGs of contradictory negatives with other negatives | Not found | [6] compares positives with negatives overall |
| Softening only the negative labels | Not novel | Fixed rules in [6, 14, 19] |
| A controlled test of whether that helps | Not found | [6] reports mixed internal scores without intervals; [14, 19] do not isolate the effect |
| Acquisition cues predicting the label inside CODE-15% | Not found | [10] and [1] compare datasets |

"Not found" means not found in this search. It is not proof of novelty.

## 4. Research gaps and candidate contributions
**Gap 1. Hidden positives among self-reported negatives (recommended).** Three teams soften negative labels, but none shows with a control that it helps [6, 14, 19]. One of them also discards the self-reported positives as unreliable [19], which the later serology data do not support [2]. In our audit, RBBB was present in 17.1% of negatives from contradictory patients, 2.3% of consistent negatives and about 20% of positives. RBBB is an established Chagas sign (odds ratio 4.60) [26].
Question: do negatives from contradictory patients look like positives, and does softening negatives improve screening beyond shuffled weights?

**Gap 2. Acquisition cues inside CODE-15%.** In our pilot, acquisition descriptors alone predicted the label with AUC 0.73. Some also reflect physiology, so amplitude and true device traits must be separated.
Question: how much of the measured performance disappears when these cues are controlled?

**Gap 3. Evaluation against noisy test labels.** Hidden positives among the test negatives count as false alarms, which can distort model ranking [31].
Question: does the ranking of models change under recording-level, patient-level and noise-adjusted labels?

| Criterion | Gap 1 | Gap 2 | Gap 3 |
|---|---|---|---|
| Evidence that the problem is real | Strong, external | Moderate, pilot only | Moderate |
| Testable with the two public datasets | Yes | Yes | Yes |
| Risk of overlap | High for the method, low for the audit and controlled test | Medium | Low |
| Risk of a negative result | High for the method, but still publishable as a controlled finding | Low | Low |

## 5. Recommended research question
**Do self-reported negative labels in CODE-15% hide Chagas-like ECGs, and does softening them improve risk prioritisation beyond what a shuffled control and acquisition cues explain?**

The contribution is the audit and the controlled evaluation, **not a new learning method**. Gaps 2 and 3 supply the controls.

Working title: **"Hidden Positives in Self-Reported Labels: An Audit and Controlled Evaluation for ECG-Based Chagas Disease Screening."**

Planned comparison, fixed before the full run:
1. Ordinary training.
2. Symmetric methods: generalised cross entropy and bootstrapping.
3. Published soft labels: patient average, and the RBBB/AF rule.
4. Asymmetric weights learned from the data: suspicious negatives count less, positives keep full weight.
5. Control: the same weights shuffled among negatives.

Softening is called useful only if method 3 or 4 beats 1 and 5 on CODE-15% **and** does not lose SaMi-Trop capture. If the RBBB rule is used in training, RBBB cannot also serve as evidence that it worked. Contradictory negatives in the test split serve as an extra check, without being used for training decisions.

## 6. Correction to the pilot
The pilot method also down-weighted *positives* that looked atypical. If about 89% of self-reported positives are correct [2], this mostly discards true cases, which may explain part of its poor result. The change above follows from published evidence, not from tuning on the pilot test scores. The pilot stays on record as a negative result. **The Kaggle notebook does not contain the new comparison yet.**

SaMi-Trop and CODE come from the same telehealth network and overlap [3]. We compared all 1,610 usable SaMi-Trop recordings with the three processed CODE-15% parts: there was no identical recording, and the closest matches belonged to patients of different age or sex. This must be repeated on all 18 parts. The same patient with a *different* ECG in both datasets cannot be detected, because the identifiers are not linked.

## 7. Literature matrix
The complete matrix with authors, metrics and links is in `literature_matrix.csv`.

| No. | Paper | Year | Data | Result | Gap | Read |
|---|---|---|---|---|---|---|
| 1 | Reyna et al. | 2026 | CODE-15% (345,779 ECGs), SaMi-Trop (1,631), PTB-XL (21,799); hidden REDS-II, SaMi-Trop 3, ELSA-Brasil | Best model 0.468 on REDS-II, 0.125 on ELSA-Brasil; ensemble 0.389 and 0.146. A spectral model separates the six datasets, with importance peaks near 60 and 120 Hz | Mains noise is shown to identify datasets; its link to the label inside CODE-15% is not analysed | Key passages of full text |
| 2 | Ribeiro et al. | 2026 | Prospective, 107 municipalities; 59,154 people scored, 3,509 tested by serology | AUROC 0.776 with questions, 0.645 for ECG alone; sensitivity 34.3%, specificity 91.6%. Serology confirmed 89.3% of self-reported cases; 47.6% of confirmed cases had not reported the disease | Key evidence on both types of label error | Key passages of full text |
| 3 | Jidling et al. | 2023 | CODE and SaMi-Trop (over 2 million ECGs); external REDS-II (631 patients) and ELSA-Brasil (13,739) | 0.80 internal; 0.68 REDS-II; 0.59 ELSA-Brasil; 0.82 and 0.77 for cardiomyopathy only | Suggests label-noise methods as future work. Notes that SaMi-Trop and CODE overlap | Key passages of full text |
| 4 | Wen & Kang | 2026 | Challenge data | 0.163 on the hidden test set | Already uses 'reliability-aware' as its main claim | Abstract |
| 5 | Wen & Kang | 2025 | CODE-15%, SaMi-Trop, PTB-XL | 0.451 internal, 0.245 validation, 0.163 test; rank 32 of 40 | One trust level for all CODE-15% labels: positives and negatives are not separated | Key passages of full text |
| 6 | Hong et al. | 2025 | CODE-15%, SaMi-Trop, PTB-XL | 0.402 internal, 0.360 validation, 0.280 test; rank 3 | Closest prior work. Soft labels raised one internal score (0.320 to 0.356) and lowered another (CODE-15%: 0.411 to 0.385), so their value is unresolved | Full text |
| 7 | Stenhede & Ranjbar | 2025 | MIMIC-IV-ECG pretraining; CODE-15%, SaMi-Trop | 0.439 and AUROC 0.840 in cross-validation; 0.412 validation; 0.269 test; rank 5 | Already reports the 1,825 patients with contradictory labels; does not examine their ECGs | Key passages of full text |
| 8 | Van Santvliet et al. | 2025 | CODE-15%, SaMi-Trop, PTB-XL | 0.490 internal, 0.445 validation, 0.323 test; rank 1 | Counters the shortcut by augmentation without measuring its strength | Key passages of full text |
| 9 | Van Santvliet et al. | 2026 | Challenge data | 0.432 validation, 0.293 test | Shortcut shown for PTB-XL, not inside CODE-15% | Abstract |
| 10 | Dupont & Povinelli | 2025 | 2,000 training and 400 evaluation records from SaMi-Trop, CODE-15%, PTB-XL | 50/60 Hz ratio alone: accuracy 65%; spectral tree 96.7%; masked model 0.234 internal; unmasked model 0.112 test, rank 37 of 41 | Compares datasets only; no test within CODE-15% | Full text |
| 11 | Dong et al. | 2025 | SaMi-Trop, PTB-XL (CODE-15% excluded) | 0.824 internal; 0.173 test; rank 31 of 41 | Shows that perfect source-label coupling inflates internal scores | Key passages of full text |
| 12 | Haidamous et al. | 2025 | Challenge data; CODE-15% abnormal ECGs treated as unlabelled | 0.585 internal, 0.350 validation, 0.144 test; rank 35 of 40 | Treats noise as semi-supervised learning; does not use the direction of the noise | Key passages of full text |
| 13 | Singstad et al. | 2025 | CODE-15%, SaMi-Trop, PTB-XL | CODE-15% + SaMi-Trop: AUROC 0.81 internal, 0.226 test, rank 12; fine-tuning on SaMi-Trop + PTB-XL: 0.040 validation | Warns that zero padding can become a Chagas cue | Key passages of full text |
| 14 | Schots et al. | 2025 | Challenge data | 0.402 and AUROC 0.842 internal; 0.192 test; rank 27 | Softens negatives by a fixed rule; effect not isolated | Key passages of full text |
| 15 | Chen et al. | 2025 | Challenge data, CODE-15% undersampled | 0.379 validation, 0.238 test; rank 10 | Confidence filtering is already published | Key passages of full text |
| 16 | Im et al. | 2026 | Challenge data | 0.347 validation, 0.218 test; rank 17 of 41 | Weights depend on source, not on label sign | Abstract |
| 17 | Zhu et al. | 2026 | Challenge data | 0.255 test (follow-up entry) | Soft labels again without noise direction | Abstract |
| 18 | Patidar | 2026 | Challenge data | 0.205; AUROC 0.637; AUPRC 0.120 on hidden test | Feature models are competitive with mid-ranked deep models | Abstract |
| 19 | Li | 2025 | SaMi-Trop (1,631), PTB-XL (21,000), CODE-15% negatives only (28,569) | 0.34 internal, 0.372 validation, 0.200 test | Softens negatives but discards all self-reported positives, assuming they are often wrong | Key passages of full text |
| 20 | Fonseca et al. | 2026 | 1,115 adults screened, 112 tested by serology | Sensitivity 100% (69-100), specificity 40% (30-50), PPV 12% | Clinical variables matter; not available in CODE-15% | Abstract |
| 21 | Brito et al. | 2021 | SaMi-Trop, 1,304 participants | 0.839; sensitivity 73%, specificity 83% | SaMi-Trop represents advanced disease | Abstract |
| 22 | Cardoso et al. | 2016 | SaMi-Trop, 1,959 patients, 21 municipalities | Mostly women aged 50-74 with known disease for more than 10 years | Positive-only evaluation; not representative of silent infection | Abstract |
| 23 | Lima et al. | 2021 | CODE, 1,558,415 patients; ELSA-Brasil 14,236; SaMi-Trop 1,631 | HR 1.79 when ECG-age exceeds age by more than 8 years | Source publication for CODE-15% | Abstract |
| 24 | Ribeiro et al. | 2020 | CODE, more than 2 million ECGs | F1 above 80%, specificity above 99% for six abnormalities | Architecture baseline for these data | Abstract |
| 25 | Abreu et al. | 2026 | CODE-II: 2,735,269 ECGs, 2,093,807 patients | Better transfer to PTB-XL and CPSC 2018 than larger datasets | Possible future pretraining source | Abstract |
| 26 | Rojas et al. | 2018 | 49 studies; 12,276 Chagas and 21,747 non-Chagas | RBBB 4.60; RBBB with LAFB 3.34; AF 2.11; first-degree AV block 1.71 | Justifies RBBB as an independent marker for auditing labels | Abstract |
| 27 | Wei et al. | 2024 | 60 papers, 2016-2023 | Recommends robust losses, weighting and curricula as first steps | Treat label noise as a standard element | Abstract |
| 28 | Song et al. | 2023 | 62 methods | Five groups of robust training methods | Methods for comparison | Abstract |
| 29 | Northcutt et al. | 2019 | General | Estimates the joint distribution of noisy and true labels | Can represent different error rates for positives and negatives | Record only |
| 30 | Zhang & Sabuncu | 2018 | General | Noise-robust loss between MAE and cross entropy | Baseline already in our pipeline | Record only |
| 31 | Gallego Vázquez et al. | 2022 | PhysioNet/CinC 2021 ECGs | About 3% better under high noise | Same problem here: test labels are noisy too | Abstract |
| 32 | DeGrave et al. | 2020 | Chest radiographs (COVID-19) | Models used confounders and failed in new hospitals | Template for a shortcut audit | Abstract |
| 33 | Li et al. | 2025 | Four arrhythmia databases | 0.768 accuracy on MIT-BIH; F1 0.898 on INCART | Needs several labelled sources; we have two, one without negatives | Abstract |
| 34 | Zubair & Yoon | 2022 | Heartbeat classification | 99.81% intra-patient, 96.36% inter-patient | Shows why patient-wise splits matter | Abstract |
| 35 | Baj et al. | 2023 | ECGs for new-onset AF, up to 150,000 | CNN AUROC 0.75 at n = 10,000 and 0.80 at 150,000; imbalance correction worsened calibration (0.014 to 0.17) | Recalibrate after negative sampling, as our pipeline does | Abstract |
| 36 | Ayano et al. | 2022 | Systematic review | Overview of methods and datasets | Explanations are supporting evidence only | Abstract |
| 37 | Bickmann et al. | 2026 | PTB-XL; 24 preprocessing combinations, 10 repeats | Effect depends on the architecture; CNNs did best on raw ECGs | Raw ECGs may help partly through artefacts: test within CODE-15% | Abstract |
| 38 | Feyisa et al. | 2022 | PTB-XL | F1 0.72 and AUROC 0.93 for five superclasses | Small networks are sufficient for many ECG tasks | Abstract |
| 39 | Strodthoff et al. | 2021 | PTB-XL, ICBEB2018 | ResNet and Inception networks strongest | Supports our choice of architectures | Abstract |
| 40 | Zvuloni et al. | 2023 | 2.3 million 12-lead ECGs | No meaningful gain from deep learning for diagnosis; clear gain for age | Agrees with our pilot, where a CNN did not beat LightGBM | Abstract |

## References

1. Reyna MA, Saghafi S, Koscova Z, Weigle A, Pavlus J, Elola A, et al. Detection of Chagas disease from the ECG: the George B. Moody PhysioNet Challenge 2025. Physiological measurement 47(10), 2026. https://doi.org/10.1088/1361-6579/aead44
2. Ribeiro ALP, Cardoso CS, Taconeli CA, Di Lorenzo Oliveira C, Gomes PR, Oliveira-da Silva LC, et al. Opportunistic Screening for Chagas Disease Using an Artificial Intelligence-Enabled ECG: Prospective Evaluation of Feasibility and Diagnostic Accuracy. Circulation 154(10):879-891, 2026. https://doi.org/10.1161/CIRCULATIONAHA.125.078949
3. Jidling C, Gedon D, Schön TB, Oliveira CDL, Cardoso CS, Ferreira AM, et al. Screening for Chagas disease from the electrocardiogram using a deep neural network. PLoS neglected tropical diseases 17(7):e0011118, 2023. https://doi.org/10.1371/journal.pntd.0011118
4. Wen H, Kang J. Reliability-aware hierarchical learning for Chagas disease screening from 12-lead ECGs: tackling label uncertainty and class imbalance. Physiological measurement 47(9), 2026. https://doi.org/10.1088/1361-6579/ae98e0
5. Wen H, Kang J. Reliability-Aware Hierarchical Learning for Chagas Detection from Electrocardiogram under Expert Label Scarcity. Computing in Cardiology 2025, vol. 52, 2025. https://doi.org/10.22489/CinC.2025.309
6. Hong C, Chou C-T, González S. Managing Label Uncertainty in the Detection of Chagas Disease from the ECG. Computing in Cardiology 2025, vol. 52, 2025. https://doi.org/10.22489/CinC.2025.100
7. Stenhede E, Ranjbar A. Biomarker-Based Pretraining for Chagas Disease Screening in Electrocardiograms. Computing in Cardiology 2025, vol. 52; arXiv:2604.09782 (2026), 2025. https://doi.org/10.22489/CinC.2025.298
8. Van Santvliet L, Nguyen PX, Vandenberk B, De Vos M. Detecting Chagas Disease Using a Vision Transformer-based ECG Foundation Model. Computing in Cardiology 2025, vol. 52, 2025. https://doi.org/10.22489/CinC.2025.019
9. Van Santvliet L, Nguyen PX, Vandenberk B, De Vos M. Unraveling representational biases and Chagas disease phenotypes in the latent space of an ECG foundation model. Physiological measurement 47(12), 2026. https://doi.org/10.1088/1361-6579/aecc92
10. Dupont M, Povinelli RJ. On Spurious Features When Predicting Chagas. Computing in Cardiology 2025, vol. 52, 2025. https://doi.org/10.22489/CinC.2025.192
11. Dong T, Bao X, Bi J, Chatterjee S. Domain-Adversarial Pretrained Encoder for ECG-Based Chagas Disease Screening. Computing in Cardiology 2025, vol. 52, 2025. https://doi.org/10.22489/CinC.2025.091
12. Haidamous J, Hempel P, Rohr M, Dege TC, Vollmer M, Spicher N, et al. Detecting Chagas Disease from the ECG with Sharpness Aware Minimization and Domain Adversarial Learning. Computing in Cardiology 2025, vol. 52, 2025. https://doi.org/10.22489/CinC.2025.037
13. Singstad B-J, Eidheim NO, Guruge AR, Lysaker OM, Nunavath V. Auxiliary Pretraining and Fine-Tuning Across Heterogeneous Datasets for ECG-Based Chagas Disease Detection. Computing in Cardiology 2025, vol. 52, 2025. https://doi.org/10.22489/CinC.2025.179
14. Schots BBS, Arends BKO, Ahmetagic D, Pizarro CS, Paquaij T, van der Harst P, et al. Transfer Learning and Soft Labels Enable Robust ECG-Based Detection of Chagas Disease. Computing in Cardiology 2025, vol. 52, 2025. https://doi.org/10.22489/CinC.2025.332
15. Chen P, Yu B, Wu W. Foundation Model-Drive High-Confidence Electrocardiogram-Based Chagas Disease Detection. Computing in Cardiology 2025, vol. 52, 2025. https://doi.org/10.22489/CinC.2025.477
16. Im H, Lee N, Kang T, Kim T, Kim D, Lee D, et al. Auxiliary-conditioned cross-attention with physiologically interpretable features for chagas disease detection from 12-lead ECGs. Physiological measurement 47(7), 2026. https://doi.org/10.1088/1361-6579/ae8b72
17. Zhu Z, Zhang J, Xia C, Qiu S, Wang J, Li H, et al. Robust detection of Chagas disease via spatio-temporal masked autoencoder. Physiological measurement 47(11), 2026. https://doi.org/10.1088/1361-6579/aebcbf
18. Patidar S. Automated detection of Chagas disease from ECG signals using wavelet scattering transform and RUSBoost classifier. Physiological measurement 47(3), 2026. https://doi.org/10.1088/1361-6579/ae4b82
19. Li E. One-Dimensional ConvNeXt for Chagas Disease Screening from 12-Lead ECGs. Computing in Cardiology 2025, vol. 52, 2025. https://doi.org/10.22489/CinC.2025.077
20. Fonseca IMG, Nunes MCP, Sable C, Mendoza RF, Santos FLN, Gomes PR, et al. Artificial Intelligence-Enhanced Electrocardiography Analysis for Diagnosing Chagas Disease. Arquivos brasileiros de cardiologia 123(5):e20260032, 2026. https://doi.org/10.36660/abc.20260032
21. Brito BOF, Attia ZI, Martins LNA, Perel P, Nunes MCP, Sabino EC, et al. Left ventricular systolic dysfunction predicted by artificial intelligence using the electrocardiogram in Chagas disease patients-The SaMi-Trop cohort. PLoS neglected tropical diseases 15(12):e0009974, 2021. https://doi.org/10.1371/journal.pntd.0009974
22. Cardoso CS, Sabino EC, Oliveira CD, de Oliveira LC, Ferreira AM, Cunha-Neto E, et al. Longitudinal study of patients with chronic Chagas cardiomyopathy in Brazil (SaMi-Trop project): a cohort profile. BMJ open 6(5):e011181, 2016. https://doi.org/10.1136/bmjopen-2016-011181
23. Lima EM, Ribeiro AH, Paixão GMM, Ribeiro MH, Pinto-Filho MM, Gomes PR, et al. Deep neural network-estimated electrocardiographic age as a mortality predictor. Nature communications 12(1):5117, 2021. https://doi.org/10.1038/s41467-021-25351-7
24. Ribeiro AH, Ribeiro MH, Paixão GMM, Oliveira DM, Gomes PR, Canazart JA, et al. Automatic diagnosis of the 12-lead ECG using a deep neural network. Nature communications 11(1):1760, 2020. https://doi.org/10.1038/s41467-020-15432-4
25. Abreu PEOGB, Paixão GMM, Li J, Gomes PR, Macfarlane PW, Oliveira ACS, et al. CODE-II: a large-scale dataset for artificial intelligence in ECG analysis. NPJ digital medicine 9(1), 2026. https://doi.org/10.1038/s41746-026-02704-4
26. Rojas LZ, Glisic M, Pletsch-Borba L, Echeverría LE, Bramer WM, Bano A, et al. Electrocardiographic abnormalities in Chagas disease in the general population: A systematic review and meta-analysis. PLoS neglected tropical diseases 12(6):e0006567, 2018. https://doi.org/10.1371/journal.pntd.0006567
27. Wei Y, Deng Y, Sun C, Lin M, Jiang H, Peng Y. Deep learning with noisy labels in medical prediction problems: a scoping review. Journal of the American Medical Informatics Association : JAMIA 31(7):1596-1607, 2024. https://doi.org/10.1093/jamia/ocae108
28. Song H, Kim M, Park D, Shin Y, Lee JG. Learning From Noisy Labels With Deep Neural Networks: A Survey. IEEE transactions on neural networks and learning systems 34(11):8135-8153, 2023. https://doi.org/10.1109/TNNLS.2022.3152527
29. Northcutt CG, Jiang L, Chuang IL. Confident Learning: Estimating Uncertainty in Dataset Labels. arXiv:1911.00068, 2019. https://doi.org/10.48550/arXiv.1911.00068
30. Zhang Z, Sabuncu MR. Generalized Cross Entropy Loss for Training Deep Neural Networks with Noisy Labels. arXiv:1805.07836, 2018. https://doi.org/10.48550/arXiv.1805.07836
31. Gallego Vázquez C, Breuss A, Gnarra O, Portmann J, Madaffari A, Da Poian G. Label noise and self-learning label correction in cardiac abnormalities classification. Physiological measurement 43(9), 2022. https://doi.org/10.1088/1361-6579/ac89cb
32. DeGrave AJ, Janizek JD, Lee SI. AI for radiographic COVID-19 detection selects shortcuts over signal. medRxiv : the preprint server for health sciences, 2020. https://doi.org/10.1101/2020.09.13.20193565
33. Li R, Aierken Y, Xu Y, Liu J, Tang Y. Research on cross-dataset cardiac signal domain generalization and feature interpretability. Scientific reports 16(1):3138, 2025. https://doi.org/10.1038/s41598-025-33057-9
34. Zubair M, Yoon C. Cost-Sensitive Learning for Anomaly Detection in Imbalanced ECG Data Using Convolutional Neural Networks. Sensors (Basel, Switzerland) 22(11), 2022. https://doi.org/10.3390/s22114075
35. Baj G, Gandin I, Scagnetto A, Bortolussi L, Cappelletto C, Di Lenarda A, et al. Comparison of discrimination and calibration performance of ECG-based machine learning models for prediction of new-onset atrial fibrillation. BMC medical research methodology 23(1):169, 2023. https://doi.org/10.1186/s12874-023-01989-3
36. Ayano YM, Schwenker F, Dufera BD, Debelee TG. Interpretable Machine Learning Techniques in ECG-Based Heart Disease Classification: A Systematic Review. Diagnostics (Basel, Switzerland) 13(1), 2022. https://doi.org/10.3390/diagnostics13010111
37. Bickmann L, Plagwitz L, Büscher A, Varghese J. Architecture-Specific Impact of Preprocessing on Machine Learning Models for ECG Classification. Studies in health technology and informatics 336:529-533, 2026. https://doi.org/10.3233/SHTI260227
38. Feyisa DW, Debelee TG, Ayano YM, Kebede SR, Assore TF. Lightweight Multireceptive Field CNN for 12-Lead ECG Signal Classification. Computational intelligence and neuroscience 2022:8413294, 2022. https://doi.org/10.1155/2022/8413294
39. Strodthoff N, Wagner P, Schaeffter T, Samek W. Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL. IEEE journal of biomedical and health informatics 25(5):1519-1528, 2021. https://doi.org/10.1109/JBHI.2020.3022989
40. Zvuloni E, Read J, Ribeiro AH, Ribeiro ALP, Behar JA. On Merging Feature Engineering and Deep Learning for Diagnosis, Risk Prediction and Age Estimation Based on the 12-Lead ECG. IEEE transactions on bio-medical engineering 70(7):2227-2236, 2023. https://doi.org/10.1109/TBME.2023.3239527
