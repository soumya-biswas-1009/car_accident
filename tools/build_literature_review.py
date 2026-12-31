"""Builds docs/literature_review/{literature_matrix.csv, literature_review.md} and docs/pdf/literature_review.pdf."""
import html
import json
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

root = Path(__file__).parents[1]
D = root / "docs/literature_review"
P = json.loads((D / "pubmed_records.json").read_text())
CINC = "Computing in Cardiology 2025, vol. 52"


def cinc(n, title, authors):
    return dict(title=title, authors=authors, year="2025", journal=CINC, doi=f"10.22489/CinC.2025.{n}")


def arx(i, title, authors, year):
    return dict(title=title, authors=authors, year=year, journal=f"arXiv:{i}", doi=f"10.48550/arXiv.{i}")


X = {  # not indexed in PubMed; title and authors copied from the paper or its arXiv record
    "c019": cinc("019", "Detecting Chagas Disease Using a Vision Transformer-based ECG Foundation Model", ["Van Santvliet L", "Nguyen PX", "Vandenberk B", "De Vos M"]),
    "c037": cinc("037", "Detecting Chagas Disease from the ECG with Sharpness Aware Minimization and Domain Adversarial Learning", ["Haidamous J", "Hempel P", "Rohr M", "Dege TC", "Vollmer M", "Spicher N", "Hoog Antink C"]),
    "c091": cinc("091", "Domain-Adversarial Pretrained Encoder for ECG-Based Chagas Disease Screening", ["Dong T", "Bao X", "Bi J", "Chatterjee S"]),
    "c100": cinc("100", "Managing Label Uncertainty in the Detection of Chagas Disease from the ECG", ["Hong C", "Chou C-T", "González S"]),
    "c179": cinc("179", "Auxiliary Pretraining and Fine-Tuning Across Heterogeneous Datasets for ECG-Based Chagas Disease Detection", ["Singstad B-J", "Eidheim NO", "Guruge AR", "Lysaker OM", "Nunavath V"]),
    "c192": cinc("192", "On Spurious Features When Predicting Chagas", ["Dupont M", "Povinelli RJ"]),
    "c309": cinc("309", "Reliability-Aware Hierarchical Learning for Chagas Detection from Electrocardiogram under Expert Label Scarcity", ["Wen H", "Kang J"]),
    "c332": cinc("332", "Transfer Learning and Soft Labels Enable Robust ECG-Based Detection of Chagas Disease", ["Schots BBS", "Arends BKO", "Ahmetagic D", "Pizarro CS", "Paquaij T", "van der Harst P", "van de Leur RR", "van Es R"]),
    "c477": cinc("477", "Foundation Model-Drive High-Confidence Electrocardiogram-Based Chagas Disease Detection", ["Chen P", "Yu B", "Wu W"]),
    "sten": dict(title="Biomarker-Based Pretraining for Chagas Disease Screening in Electrocardiograms", authors=["Stenhede E", "Ranjbar A"], year="2025", journal=CINC + "; arXiv:2604.09782 (2026)", doi="10.22489/CinC.2025.298"),
    "c077": cinc("077", "One-Dimensional ConvNeXt for Chagas Disease Screening from 12-Lead ECGs", ["Li E"]),
    "conf": arx("1911.00068", "Confident Learning: Estimating Uncertainty in Dataset Labels", ["Northcutt CG", "Jiang L", "Chuang IL"], "2019"),
    "gce": arx("1805.07836", "Generalized Cross Entropy Loss for Training Deep Neural Networks with Noisy Labels", ["Zhang Z", "Sabuncu MR"], "2018"),
}
F, A, K, M = "Full text", "Abstract", "Key passages of full text", "Record only"
# key, theme, dataset and sample, algorithm, metric, result, limitation, gap for this project, evidence read
ROWS = [
 ("42805232", "Chagas ECG", "CODE-15% (345,779 ECGs), SaMi-Trop (1,631), PTB-XL (21,799); hidden REDS-II, SaMi-Trop 3, ELSA-Brasil", "Challenge overview; ensemble of the best entries", "TPR@5%", "Best model 0.468 on REDS-II, 0.125 on ELSA-Brasil; ensemble 0.389 and 0.146. A spectral model separates the six datasets, with importance peaks near 60 and 120 Hz", "Largest training source is self-reported", "Mains noise is shown to identify datasets; its link to the label inside CODE-15% is not analysed", K),
 ("42576808", "Chagas ECG", "Prospective, 107 municipalities; 59,154 people scored, 3,509 tested by serology", "Residual network plus three epidemiological questions", "AUROC, sensitivity, specificity", "AUROC 0.776 with questions, 0.645 for ECG alone; sensitivity 34.3%, specificity 91.6%. Serology confirmed 89.3% of self-reported cases; 47.6% of confirmed cases had not reported the disease", "Sample enriched for model-positive people; complex weighting", "Key evidence on both types of label error", K),
 ("37399207", "Chagas ECG", "CODE and SaMi-Trop (over 2 million ECGs); external REDS-II (631 patients) and ELSA-Brasil (13,739)", "1D residual network", "AUROC", "0.80 internal; 0.68 REDS-II; 0.59 ELSA-Brasil; 0.82 and 0.77 for cardiomyopathy only", "Self-reported labels; weak for early disease", "Suggests label-noise methods as future work. Notes that SaMi-Trop and CODE overlap", K),
 ("42586153", "Chagas ECG", "Challenge data", "Provenance-based label reliability; CNN versus foundation model", "TPR@5%", "0.163 on the hidden test set", "Performance plateau attributed to disease physiology", "Already uses 'reliability-aware' as its main claim", A),
 ("c309", "Chagas ECG", "CODE-15%, SaMi-Trop, PTB-XL", "Three reliability tiers, label smoothing, upsampling, asymmetric loss", "TPR@5%", "0.451 internal, 0.245 validation, 0.163 test; rank 32 of 40", "Large internal-to-external gap", "One trust level for all CODE-15% labels: positives and negatives are not separated", K),
 ("c100", "Chagas ECG", "CODE-15%, SaMi-Trop, PTB-XL", "ResNet; soft labels from each patient's share of positive reports and from RBBB, AF, AV block; ranking loss", "TPR@5%", "0.402 internal, 0.360 validation, 0.280 test; rank 3", "Internal comparisons without intervals", "Closest prior work. Soft labels raised one internal score (0.320 to 0.356) and lowered another (CODE-15%: 0.411 to 0.385), so their value is unresolved", F),
 ("sten", "Chagas ECG", "MIMIC-IV-ECG pretraining; CODE-15%, SaMi-Trop", "Biomarker pretraining; mean label per patient", "TPR@5%, AUROC", "0.439 and AUROC 0.840 in cross-validation; 0.412 validation; 0.269 test; rank 5", "CODE-15% and SaMi-Trop labels pooled", "Already reports the 1,825 patients with contradictory labels; does not examine their ECGs", K),
 ("c019", "Chagas ECG", "CODE-15%, SaMi-Trop, PTB-XL", "Vision-transformer foundation model; synthetic mains noise", "TPR@5%", "0.490 internal, 0.445 validation, 0.323 test; rank 1", "Warns of hidden confounders such as mains noise", "Counters the shortcut by augmentation without measuring its strength", K),
 ("43159879", "Chagas ECG", "Challenge data", "Latent-space analysis of an ECG foundation model", "TPR@5%", "0.432 validation, 0.293 test", "PTB-XL is single-class and demographically distinct, and is used as a shortcut", "Shortcut shown for PTB-XL, not inside CODE-15%", A),
 ("c192", "Chagas ECG", "2,000 training and 400 evaluation records from SaMi-Trop, CODE-15%, PTB-XL", "Single-feature models, Kolmogorov-Smirnov masking, decision trees", "TPR@5%, accuracy", "50/60 Hz ratio alone: accuracy 65%; spectral tree 96.7%; masked model 0.234 internal; unmasked model 0.112 test, rank 37 of 41", "Single features only; masked model not submitted", "Compares datasets only; no test within CODE-15%", F),
 ("c091", "Chagas ECG", "SaMi-Trop, PTB-XL (CODE-15% excluded)", "Domain-adversarial encoder, four classes", "TPR@5%, AUROC", "0.824 internal; 0.173 test; rank 31 of 41", "Severe drop outside the training data", "Shows that perfect source-label coupling inflates internal scores", K),
 ("c037", "Chagas ECG", "Challenge data; CODE-15% abnormal ECGs treated as unlabelled", "ECGFounder, sharpness-aware minimisation, domain-adversarial learning, FixMatch", "TPR@5%", "0.585 internal, 0.350 validation, 0.144 test; rank 35 of 40", "Local score overestimated performance", "Treats noise as semi-supervised learning; does not use the direction of the noise", K),
 ("c179", "Chagas ECG", "CODE-15%, SaMi-Trop, PTB-XL", "Pretraining and fine-tuning combinations", "TPR@5%, AUROC", "CODE-15% + SaMi-Trop: AUROC 0.81 internal, 0.226 test, rank 12; fine-tuning on SaMi-Trop + PTB-XL: 0.040 validation", "Acquisition and selection bias", "Warns that zero padding can become a Chagas cue", K),
 ("c332", "Chagas ECG", "Challenge data", "Transfer learning; soft labels for negatives with RBBB (0.34) or AF (0.12)", "TPR@5%, AUROC", "0.402 and AUROC 0.842 internal; 0.192 test; rank 27", "Label noise remained a challenge", "Softens negatives by a fixed rule; effect not isolated", K),
 ("c477", "Chagas ECG", "Challenge data, CODE-15% undersampled", "Confidence-based sample selection; foundation model", "TPR@5%", "0.379 validation, 0.238 test; rank 10", "Ensemble not better than a single model", "Confidence filtering is already published", K),
 ("42456743", "Chagas ECG", "Challenge data", "ResNet, GRU, cross-attention with QRS features; source-weighted loss", "TPR@5%", "0.347 validation, 0.218 test; rank 17 of 41", "Difficult generalisation between cohorts", "Weights depend on source, not on label sign", A),
 ("42970825", "Chagas ECG", "Challenge data", "Spatio-temporal masked autoencoder, soft labels", "TPR@5%", "0.255 test (follow-up entry)", "Preliminary verification", "Soft labels again without noise direction", A),
 ("41759298", "Chagas ECG", "Challenge data", "Wavelet scattering, HRV, RUSBoost", "TPR@5%, AUROC, AUPRC", "0.205; AUROC 0.637; AUPRC 0.120 on hidden test", "Low F1 (0.107)", "Feature models are competitive with mid-ranked deep models", A),
 ("c077", "Chagas ECG", "SaMi-Trop (1,631), PTB-XL (21,000), CODE-15% negatives only (28,569)", "1D ConvNeXt; label smoothing on self-reported negatives only; focal and ranking loss", "TPR@5%", "0.34 internal, 0.372 validation, 0.200 test", "Effect of the smoothing not reported separately", "Softens negatives but discards all self-reported positives, assuming they are often wrong", K),
 ("42484213", "Chagas ECG", "1,115 adults screened, 112 tested by serology", "AI-ECG plus three clinical variables", "Sensitivity, specificity", "Sensitivity 100% (69-100), specificity 40% (30-50), PPV 12%", "13 positives only", "Clinical variables matter; not available in CODE-15%", A),
 ("34871321", "Chagas ECG", "SaMi-Trop, 1,304 participants", "AI-ECG for ventricular dysfunction", "AUROC", "0.839; sensitivity 73%, specificity 83%", "Cross-sectional", "SaMi-Trop represents advanced disease", A),
 ("27147390", "Datasets", "SaMi-Trop, 1,959 patients, 21 municipalities", "Cohort profile", "-", "Mostly women aged 50-74 with known disease for more than 10 years", "Chronic cardiomyopathy only, no negatives", "Positive-only evaluation; not representative of silent infection", A),
 ("34433816", "Datasets", "CODE, 1,558,415 patients; ELSA-Brasil 14,236; SaMi-Trop 1,631", "Residual network for ECG-age", "Hazard ratio", "HR 1.79 when ECG-age exceeds age by more than 8 years", "Not a Chagas study", "Source publication for CODE-15%", A),
 ("32273514", "Datasets", "CODE, more than 2 million ECGs", "Residual network", "F1, specificity", "F1 above 80%, specificity above 99% for six abnormalities", "No Chagas label", "Architecture baseline for these data", A),
 ("42185490", "Datasets", "CODE-II: 2,735,269 ECGs, 2,093,807 patients", "Dataset, 66 classes", "Transfer performance", "Better transfer to PTB-XL and CPSC 2018 than larger datasets", "Chagas labels not mentioned in the abstract", "Possible future pretraining source", A),
 ("29897909", "Clinical", "49 studies; 12,276 Chagas and 21,747 non-Chagas", "Meta-analysis", "Odds ratio", "RBBB 4.60; RBBB with LAFB 3.34; AF 2.11; first-degree AV block 1.71", "Heterogeneous studies", "Justifies RBBB as an independent marker for auditing labels", A),
 ("38814164", "Label noise", "60 papers, 2016-2023", "Scoping review, medical deep learning", "-", "Recommends robust losses, weighting and curricula as first steps", "Adoption in medicine remains limited", "Treat label noise as a standard element", A),
 ("35254993", "Label noise", "62 methods", "Survey", "-", "Five groups of robust training methods", "General machine learning", "Methods for comparison", A),
 ("conf", "Label noise", "General", "Confident learning", "-", "Estimates the joint distribution of noisy and true labels", "Assumes class-conditional noise", "Can represent different error rates for positives and negatives", M),
 ("gce", "Label noise", "General", "Generalised cross entropy", "-", "Noise-robust loss between MAE and cross entropy", "Does not use noise direction", "Baseline already in our pipeline", M),
 ("35970176", "Label noise", "PhysioNet/CinC 2021 ECGs", "Self-learning label correction", "Challenge score", "About 3% better under high noise", "Unknown noise in the test labels", "Same problem here: test labels are noisy too", A),
 ("32995822", "Shortcuts", "Chest radiographs (COVID-19)", "Explainability audit", "-", "Models used confounders and failed in new hospitals", "Preprint of the later journal version", "Template for a shortcut audit", A),
 ("41423667", "Domain shift", "Four arrhythmia databases", "Domain-invariant transformer", "Accuracy, F1", "0.768 accuracy on MIT-BIH; F1 0.898 on INCART", "Beat-level arrhythmia task", "Needs several labelled sources; we have two, one without negatives", A),
 ("35684694", "Imbalance", "Heartbeat classification", "Cost-sensitive loss", "Accuracy", "99.81% intra-patient, 96.36% inter-patient", "Accuracy under imbalance", "Shows why patient-wise splits matter", A),
 ("37481514", "Calibration", "ECGs for new-onset AF, up to 150,000", "CNN, XGBoost, logistic regression", "AUROC, calibration index", "CNN AUROC 0.75 at n = 10,000 and 0.80 at 150,000; imbalance correction worsened calibration (0.014 to 0.17)", "Single task", "Recalibrate after negative sampling, as our pipeline does", A),
 ("36611403", "Explainability", "Systematic review", "Interpretable ML for ECG", "-", "Overview of methods and datasets", "Interpretation methods have limits", "Explanations are supporting evidence only", A),
 ("42174902", "Preprocessing", "PTB-XL; 24 preprocessing combinations, 10 repeats", "CNN, wavelet and transformer models", "Classification performance", "Effect depends on the architecture; CNNs did best on raw ECGs", "One dataset", "Raw ECGs may help partly through artefacts: test within CODE-15%", A),
 ("35978890", "Lightweight", "PTB-XL", "Multi-receptive-field CNN", "F1, AUROC", "F1 0.72 and AUROC 0.93 for five superclasses", "One dataset", "Small networks are sufficient for many ECG tasks", A),
 ("32903191", "Benchmark", "PTB-XL, ICBEB2018", "Benchmark of deep networks", "AUROC", "ResNet and Inception networks strongest", "No Chagas task", "Supports our choice of architectures", A),
 ("37022038", "Benchmark", "2.3 million 12-lead ECGs", "Features versus deep learning", "Task-specific", "No meaningful gain from deep learning for diagnosis; clear gain for age", "Clean diagnostic labels", "Agrees with our pilot, where a CNN did not beat LightGBM", A),
]
W = {**{k: v for k, v in P.items()}, **X}
assert len(ROWS) == 40 and len({r[0] for r in ROWS}) == 40 and all(W[r[0]]["doi"] for r in ROWS)
PUB = lambda k: ("IEEE" if "IEEE" in W[k]["journal"] else W[k]["journal"].split(";")[0])  # noqa: E731
short = lambda k: f"{W[k]['authors'][0].rsplit(' ', 1)[0]}{' et al.' if len(W[k]['authors']) > 2 else (' & ' + W[k]['authors'][1].rsplit(' ', 1)[0] if len(W[k]['authors']) == 2 else '')}"  # noqa: E731


def ref(k):
    r = W[k]
    a = ", ".join(r["authors"][:6]) + (", et al" if len(r["authors"]) > 6 else "")
    v = (f" {r['vol']}" if r.get("vol") else "") + (f"({r['issue']})" if r.get("issue") else "") + (f":{r['pages']}" if r.get("pages") else "")
    return f"{a}. {r['title'].rstrip('.')}. {r['journal']}{v}, {r['year']}. https://doi.org/{r['doi']}"


df = pd.DataFrame([{"No.": i, "Paper": f"{short(r[0])}: {W[r[0]]['title'].rstrip('.')}", "Year": W[r[0]]["year"], "Publisher": PUB(r[0]), "Theme": r[1], "Dataset and sample size": r[2],
                    "Algorithm": r[3], "Evaluation metric": r[4], "Result": r[5], "Limitation": r[6], "Research gap for this project": r[7],
                    "Evidence read": r[8], "Authors": "; ".join(W[r[0]]["authors"]), "DOI": W[r[0]]["doi"], "URL": "https://doi.org/" + W[r[0]]["doi"]} for i, r in enumerate(ROWS, 1)])
df.to_csv(D / "literature_matrix.csv", index=False, encoding="utf-8-sig")
N = {r[0]: i for i, r in enumerate(ROWS, 1)}
c = lambda *k: "[" + ", ".join(str(N[x]) for x in k) + "]"  # noqa: E731
cnt = df["Evidence read"].value_counts()

SECTIONS = [
 ("1. Scope and method", f"""PubMed was searched by topic (2020-2026, with older dataset and method papers), followed by the Computing in Cardiology (CinC) 2025 archive and arXiv. All 50 Chagas papers found in the CinC 2025 archive were also scanned by keyword for methods that treat positive and negative labels differently. Forty works were selected for relevance to this project; this is a structured review, not a systematic one.

How each work was read: {cnt.get(F, 0)} in full, {cnt.get(K, 0)} through key passages of the full text, {cnt.get(A, 0)} through the abstract, and {cnt.get(M, 0)} through the bibliographic record only (well-known methods). **Read a paper in full before citing a detail from it in the thesis.** IEEE Xplore, ScienceDirect and Google Scholar were not searched directly."""),
 ("2. What the literature shows", f"""**Internal scores are much higher than external scores.** Teams scored 0.40-0.82 on their own splits but 0.14-0.32 on the hidden test set {c('c019','c100','c091','c037','c332')}. The best entry reached 0.468 on REDS-II and only 0.125 on ELSA-Brasil {c('42805232')}.

**Label uncertainty has been treated in many ways.** Published approaches include provenance-based reliability {c('42586153','c309')}, soft labels from patient history {c('c100','sten')}, soft labels from ECG findings {c('c100','c332')}, confidence filtering {c('c477')} and semi-supervised learning {c('c037')}.

**The two kinds of label error differ.** In a prospective study in the same telehealth network, serology confirmed 89.3% of self-reported cases, while 47.6% of confirmed cases had not reported the disease {c('42576808')}. If those rates held in CODE-15%, about 700 of its 6,561 positive labels would be wrong (11%), and about 5,300 of its 336,863 negative labels would hide an infection (1.6%). This is our illustration, not a measurement: the study sample was enriched for people flagged by the model.

**Shortcuts between datasets are established.** Mains noise and other acquisition traits identify the source dataset {c('42805232','c192')}, and a foundation model used PTB-XL identity as a cue {c('43159879')}.

**Deep learning is not always needed.** A study with 2.3 million ECGs found no meaningful gain for diagnosis over engineered features {c('37022038')}."""),
 ("3. What this means for our earlier ideas", f"""| Idea | Verdict | Reason |
|---|---|---|
| Label-reliability-aware learning (original title) | Not novel | Published in 2025 and 2026 {c('c309','42586153')} |
| Counting patients with contradictory labels | Not novel | The same 1,825 patients are reported in {c('sten')} |
| Averaging labels within a patient | Not novel | {c('sten','c100')} |
| Showing that datasets can be recognised | Not novel | {c('42805232','c192','43159879')} |
| Comparing the ECGs of contradictory negatives with other negatives | Not found | {c('c100')} compares positives with negatives overall |
| Softening only the negative labels | Not novel | Fixed rules in {c('c100','c332','c077')} |
| A controlled test of whether that helps | Not found | {c('c100')} reports mixed internal scores without intervals; {c('c332','c077')} do not isolate the effect |
| Acquisition cues predicting the label inside CODE-15% | Not found | {c('c192')} and {c('42805232')} compare datasets |

"Not found" means not found in this search. It is not proof of novelty."""),
 ("4. Research gaps and candidate contributions", f"""**Gap 1. Hidden positives among self-reported negatives (recommended).** Three teams soften negative labels, but none shows with a control that it helps {c('c100','c332','c077')}. One of them also discards the self-reported positives as unreliable {c('c077')}, which the later serology data do not support {c('42576808')}. In our audit, RBBB was present in 17.1% of negatives from contradictory patients, 2.3% of consistent negatives and about 20% of positives. RBBB is an established Chagas sign (odds ratio 4.60) {c('29897909')}.
Question: do negatives from contradictory patients look like positives, and does softening negatives improve screening beyond shuffled weights?

**Gap 2. Acquisition cues inside CODE-15%.** In our pilot, acquisition descriptors alone predicted the label with AUC 0.73. Some also reflect physiology, so amplitude and true device traits must be separated.
Question: how much of the measured performance disappears when these cues are controlled?

**Gap 3. Evaluation against noisy test labels.** Hidden positives among the test negatives count as false alarms, which can distort model ranking {c('35970176')}.
Question: does the ranking of models change under recording-level, patient-level and noise-adjusted labels?

| Criterion | Gap 1 | Gap 2 | Gap 3 |
|---|---|---|---|
| Evidence that the problem is real | Strong, external | Moderate, pilot only | Moderate |
| Testable with the two public datasets | Yes | Yes | Yes |
| Risk of overlap | High for the method, low for the audit and controlled test | Medium | Low |
| Risk of a negative result | High for the method, but still publishable as a controlled finding | Low | Low |"""),
 ("5. Recommended research question", """**Do self-reported negative labels in CODE-15% hide Chagas-like ECGs, and does softening them improve risk prioritisation beyond what a shuffled control and acquisition cues explain?**

The contribution is the audit and the controlled evaluation, **not a new learning method**. Gaps 2 and 3 supply the controls.

Working title: **"Hidden Positives in Self-Reported Labels: An Audit and Controlled Evaluation for ECG-Based Chagas Disease Screening."**

Planned comparison, fixed before the full run:
1. Ordinary training.
2. Symmetric methods: generalised cross entropy and bootstrapping.
3. Published soft labels: patient average, and the RBBB/AF rule.
4. Asymmetric weights learned from the data: suspicious negatives count less, positives keep full weight.
5. Control: the same weights shuffled among negatives.

Softening is called useful only if method 3 or 4 beats 1 and 5 on CODE-15% **and** does not lose SaMi-Trop capture. If the RBBB rule is used in training, RBBB cannot also serve as evidence that it worked. Contradictory negatives in the test split serve as an extra check, without being used for training decisions."""),
 ("6. Correction to the pilot", f"""The pilot method also down-weighted *positives* that looked atypical. If about 89% of self-reported positives are correct {c('42576808')}, this mostly discards true cases, which may explain part of its poor result. The change above follows from published evidence, not from tuning on the pilot test scores. The pilot stays on record as a negative result. **The Kaggle notebook does not contain the new comparison yet.**

SaMi-Trop and CODE come from the same telehealth network and overlap {c('37399207')}. We compared all 1,610 usable SaMi-Trop recordings with the three processed CODE-15% parts: there was no identical recording, and the closest matches belonged to patients of different age or sex. This must be repeated on all 18 parts. The same patient with a *different* ECG in both datasets cannot be detected, because the identifiers are not linked."""),
]
md = ["# Literature Review and Research Gap Analysis", "ECG-based Chagas screening with CODE-15% and SaMi-Trop. 40 works.", ""]
for h, b in SECTIONS:
    md += [f"## {h}", b, ""]
md += ["## 7. Literature matrix", "The complete matrix with authors, metrics and links is in `literature_matrix.csv`.", "", "| No. | Paper | Year | Data | Result | Gap | Read |", "|---|---|---|---|---|---|---|"]
md += [f"| {i} | {short(r[0])} | {W[r[0]]['year']} | {r[2]} | {r[5]} | {r[7]} | {r[8]} |" for i, r in enumerate(ROWS, 1)]
md += ["", "## References", ""] + [f"{i}. {ref(r[0])}" for i, r in enumerate(ROWS, 1)]
(D / "literature_review.md").write_text("\n".join(md) + "\n")

if __name__ == "__main__":
    import markdown
    e = html.escape
    body = "".join(f"<h2>{h}</h2>" + markdown.markdown(b.replace(").\nQuestion", ").\n\nQuestion").replace(".\nQuestion", ".\n\nQuestion").replace("run:\n1.", "run:\n\n1."), extensions=["tables"]) for h, b in SECTIONS)
    mx = "".join(f"<tr><td>{i}</td><td><b>{e(short(r[0]))}</b> {W[r[0]]['year']}<br>{e(W[r[0]]['title'].rstrip('.'))}<br><i>{e(PUB(r[0]))}</i></td>" + "".join(f"<td>{e(v)}</td>" for v in r[2:9]) + "</tr>" for i, r in enumerate(ROWS, 1))
    refs = "".join(f"<li>{e(ref(r[0]))}</li>" for r in ROWS)
    page = f"""<meta charset=utf-8><style>@page{{size:A4;margin:17mm}}@page wide{{size:A4 landscape;margin:12mm}}body{{font:10.5pt/1.5 Georgia,serif;color:#1a1a1a}}
h1{{font-size:20pt;margin:0 0 4pt}}h2{{font-size:14pt;margin:16pt 0 6pt;break-after:avoid}}table{{border-collapse:collapse;width:100%;font:8.7pt/1.4 Arial,sans-serif;margin:8pt 0}}
th,td{{border-bottom:1px solid #ccc;padding:3.5pt 5pt;text-align:left;vertical-align:top;overflow-wrap:break-word}}th{{border-bottom:1.5px solid #333}}tr{{break-inside:avoid}}li{{margin:3pt 0}}
.wide{{page:wide;break-before:page}}.wide table{{font-size:7.2pt;line-height:1.3;table-layout:fixed}}.refs{{break-before:page;font-size:8.6pt;line-height:1.42}}.sub{{color:#555}}</style>
<h1>Literature Review and Research Gap Analysis</h1><p class=sub>ECG-based Chagas screening with CODE-15% and SaMi-Trop &middot; 40 works</p>{body}
<div class=wide><h2>7. Literature matrix</h2><table><colgroup><col style='width:3%'><col style='width:18%'><col style='width:14%'><col style='width:12%'><col style='width:8%'><col style='width:17%'><col style='width:10%'><col style='width:12%'><col style='width:6%'></colgroup>
<thead><tr><th>No.</th><th>Paper, year, publisher</th><th>Dataset and sample size</th><th>Algorithm</th><th>Metric</th><th>Result</th><th>Limitation</th><th>Research gap</th><th>Read</th></tr></thead>{mx}</table></div>
<div class=refs><h2>References</h2><ol>{refs}</ol></div>"""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "p.html").write_text(page)
        (Path(d) / "r.js").write_text(f"const {{chromium}}=require('playwright');(async()=>{{const b=await chromium.launch();const p=await b.newPage();await p.goto('file://{d}/p.html');await p.pdf({{path:'{root}/docs/pdf/literature_review.pdf',preferCSSPageSize:true}});await b.close()}})()")
        subprocess.check_call(["node", f"{d}/r.js"])
