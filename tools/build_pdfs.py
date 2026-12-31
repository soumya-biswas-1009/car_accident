"""Builds docs/pdf/*.pdf from docs/pilot_results (needs Node with Playwright and Chromium)."""
import base64
import io
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image

root = Path(__file__).parents[1]
R = root / "docs/pilot_results"
T = lambda n: pd.read_csv(R / "tables" / f"{n}.csv")  # noqa: E731
img = lambda n: f'<img src="data:image/png;base64,{base64.b64encode((R / "figures" / n).read_bytes()).decode()}">'  # noqa: E731


def grid(n):
    """The four side-by-side panels as 2 x 2, so they stay readable on A4."""
    im = Image.open(R / "figures" / n).convert("RGB")
    w, h = im.width // 4, im.height
    out, b = Image.new("RGB", (2 * w, 2 * h), "white"), io.BytesIO()
    for i in range(4):
        out.paste(im.crop((i * w, 0, (i + 1) * w, h)), (i % 2 * w, i // 2 * h))
    out.save(b, "PNG")
    return f'<img src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}">'


CSS = """<meta charset=utf-8><style>body{font:10.5pt/1.5 Georgia,serif;color:#1a1a1a}h1{font-size:20pt;line-height:1.25;margin:0 0 6pt}
h2{font-size:14pt;margin:18pt 0 6pt;break-after:avoid}table{border-collapse:collapse;width:100%;font:8.5pt/1.35 Arial,sans-serif;margin:6pt 0}
tr,figure,table.short{break-inside:avoid}th,td{border-bottom:1px solid #ccc;padding:3pt 5pt;text-align:left}th{border-bottom:1.5px solid #333}
caption,figcaption{font:italic 9pt Arial,sans-serif;text-align:left;margin:4pt 0}figure{margin:10pt 0}img{width:100%}
.note{border:1px solid #999;padding:6pt 9pt;margin:9pt 0}code{font-size:9pt}.sub{color:#555}li{margin:3pt 0}</style>"""


def tab(df, cap):
    return f"<table class={'short' if len(df) < 13 else 'long'}><caption>{cap}</caption>" + df.to_html(index=False, border=0).split(">", 1)[1]


m, cap = T("code_test_ranking"), T("samitrop_capture")
cap = cap[(cap.cohort == "held-out half") & (cap.operating_point == "top5pct")].set_index("model")
ci = lambda r, k: f"{r[k]:.3f} ({r[k + '_lo']:.3f}-{r[k + '_hi']:.3f})" if pd.notna(r[k + "_lo"]) else f"{r[k]:.3f}"  # noqa: E731
main = pd.DataFrame([{"Model": r.model, "Validation PR-AUC": f"{r.val_pr_auc:.3f}", "ROC-AUC (95% CI)": ci(r, "roc_auc"),
                      "PR-AUC (95% CI)": ci(r, "pr_auc"), "TPR@5% (95% CI)": ci(r, "tpr_at_capacity"),
                      "SaMi-Trop capture": f"{cap.capture_rate[r.model]:.1%}" if r.model in cap.index else "-"} for _, r in m.iterrows()])
c = T("paired_comparisons")
cmp = pd.DataFrame({"A": c.a, "B": c.b, "Metric": c.metric, "A minus B (95% CI)": [f"{d:.4f} ({l:.4f} to {h:.4f})" for d, l, h in zip(c.difference, c.lo, c.hi)],
                    "Adjusted p": c.p_holm.map("{:.3f}".format)})
p = T("source_probe")
probe = pd.DataFrame({"Question": p.question, "Inputs": p.inputs, "Cross-validated AUC": p.cv_roc_auc.map("{:.3f}".format)})
rob = T("robustness").head(6)[["condition", "roc_auc", "pr_auc", "tpr_at_capacity"]].round(3)
st = pd.read_csv(R / "audit/dataset_statistics.csv")[["source", "recordings_read", "recordings_usable", "patients", "positives"]]
exc = pd.read_csv(R / "audit/exclusions.csv")
lab = pd.DataFrame([["Positive, consistent patient", "3,600", "58.7", "20.4%", "16.6%"], ["Positive, contradictory patient", "2,961", "62.5", "19.5%", "15.8%"],
                    ["Negative, contradictory patient", "3,670", "64.0", "17.1%", "16.1%"], ["Negative, consistent patient", "333,193", "52.9", "2.3%", "39.8%"]],
                   columns=["Group", "Recordings", "Mean age", "RBBB", "Normal ECG"])
report = CSS + f"""<h1>ECG-Based Chagas Disease Risk Prioritisation: Pilot Report</h1>
<p class=sub>CODE-15% and SaMi-Trop &middot; Experimental research, not a medical diagnostic system</p>
<div class=note><b>Status: pilot, not the final experiment.</b> It uses 3 of 18 CODE-15% parts, small networks and a CPU. The test split has
175 positives, so intervals are wide. CODE-15% labels are self-reported: results measure agreement with weak labels, not diagnostic accuracy.</div>
<h2>1. Summary</h2><ul>
<li>The candidate method, weighting labels by estimated reliability, was <b>not supported</b>: PR-AUC was 0.0185 lower than ordinary training
(95% CI 0.0062 to 0.0330 lower, adjusted p = 0.024) and no better than a shuffled-weight control.</li>
<li>1,825 of the 4,444 patients with any positive label also have a negative label on another ECG.</li>
<li>Recording characteristics alone predict the CODE-15% label with AUC 0.725. Some also reflect physiology, so this is a warning sign, not proof of a shortcut.</li>
<li>The convolutional network was not significantly better than LightGBM on ECG features.</li></ul>
<h2>2. Data</h2>{tab(st, "Table 1. Recordings processed. SaMi-Trop has no patient id; each exam counts as one patient.")}
{tab(exc, "Table 2. Excluded recordings by reason.")}
<h2>3. Label audit of the full CODE-15% metadata</h2><p>The metadata holds 345,779 recordings from 233,770 patients, equal to the published counts.
The official label file covers 343,424 of them.</p>{tab(lab, "Table 3. Labelled recordings by label and by consistency within the patient. RBBB = right bundle branch block.")}
<p>Negatives of contradictory patients resemble positives. Many may be missed positives; infection acquired between two ECGs could explain some.</p>
<h2>4. Method</h2><ul><li>Same central 5 s window for all records, padding removed, 200 Hz, 0.5-40 Hz band-pass.</li>
<li>Patient-wise split: 70% training, 10% validation, 20% test. Exact duplicate signals removed.</li>
<li>Tuning, early stopping, calibration, thresholds and model choice never used the test split.</li>
<li>95% intervals from 1,000 patient-level bootstrap samples; Holm correction for the paired comparisons.</li>
<li>SaMi-Trop has positives only, so only capture rates are reported, without specificity or AUC.</li></ul>
<h2>5. Results</h2>{tab(main, "Table 4. CODE-15% test results, ordered by validation PR-AUC. TPR@5% = positives found in the top-ranked 5%. SaMi-Trop capture = held-out half flagged at the validation top-5% threshold. ml = feature model, dl = deep model.")}
<figure>{grid("evaluation.png")}<figcaption>Figure 1. ROC, precision-recall, calibration and risk scores.</figcaption></figure>
{tab(cmp, "Table 5. Paired comparisons.")}
<h2>6. Source confounding</h2>{tab(probe, "Table 6. How well different inputs identify the dataset or the label.")}
<p>The unfiltered model (<code>dl_main_bce_minimal</code>) had the highest CODE-15% ROC-AUC (0.774) but the lowest SaMi-Trop capture (18.8%). It was trained with one seed only.</p>
<h2>7. Robustness and explanation</h2>{tab(rob, "Table 7. dl_cnn_bce under signal corruption.")}
<figure>{img("shap.png").replace("<img", "<img style='width:65%'")}<figcaption>Figure 2. LightGBM feature importance. It describes the model, not biological causes.</figcaption></figure>
<h2>8. Relation to published work</h2><p>Based on abstracts and search results, not full-text reading. Hidden-test scores use other cohorts and are not directly comparable with Table 4.</p><ul>
<li>Wen and Kang, 2026, Physiol. Meas. 47(9), doi 10.1088/1361-6579/ae98e0: reliability-aware learning for Chagas ECG screening, Challenge score 0.163. It overlaps with the provisional title, which must change.</li>
<li>Reyna et al., 2026, Physiol. Meas. 47(10):105010, doi 10.1088/1361-6579/aead44: Challenge results; the top model reached TPR@5% 0.468 on REDS-II and 0.125 on ELSA-Brasil.</li>
<li>Jidling et al., 2023, PLoS Negl. Trop. Dis., doi 10.1371/journal.pntd.0011118: external AUC 0.68 (REDS-II) and 0.59 (ELSA-Brasil).</li></ul>
<h2>9. Limitations and next steps</h2><ul><li>All 18 parts, larger networks and more seeds are still to be run on Kaggle.</li>
<li>These test patients are also in the final test split, so models must not be tuned on these results.</li>
<li>SaMi-Trop patients have Chagas cardiomyopathy; results do not transfer to silent infection.</li>
<li>The full literature review, final title, thesis and paper are not finished.</li></ul>"""
guide = CSS + """<h1>Kaggle Run Guide</h1><p class=sub>chagas_ecg_kaggle.ipynb &middot; Experimental research, not a medical diagnostic system</p>
<div class=note>The notebook was tested on synthetic data, and its code on real data (CPU). It has not yet been run on Kaggle itself or on a GPU.</div>
<h2>1. Import</h2><ol><li>On kaggle.com choose <b>Create &rarr; New Notebook</b>, then <b>File &rarr; Import Notebook</b>, and upload <code>chagas_ecg_kaggle.ipynb</code>.</li>
<li>In the settings panel turn <b>Internet on</b> (Kaggle may ask for phone verification). Leave the accelerator at <b>None</b>.</li></ol>
<h2>2. Run three modes in order</h2><p>Set <code>MODE</code> in the first code cell, then choose <b>Save Version &rarr; Save &amp; Run All</b>.</p>
<table><tr><th>MODE</th><th>What it does</th><th>Data</th></tr><tr><td>"synthetic"</td><td>Software test. The numbers mean nothing.</td><td>Generated</td></tr>
<tr><td>"subset"</td><td>Trial on real data</td><td>SaMi-Trop and 2 CODE-15% parts, about 5.6 GB</td></tr><tr><td>"full"</td><td>Final experiment</td><td>SaMi-Trop and all 18 parts, about 45 GB; roughly 1-3 h to download</td></tr></table>
<h2>3. If the last line says INCOMPLETE</h2><p>The notebook stops itself after 10.5 hours, because Kaggle keeps output only from runs that end normally.</p><ol>
<li>Open the finished version, go to <b>Output</b>, and create a new Kaggle Dataset from it.</li><li>Attach that dataset to the notebook with <b>Add Input</b>.</li>
<li>If only deep models are missing, turn the <b>GPU on</b>.</li><li>Save &amp; Run All again. Finished work is reused.</li>
<li>Keep the first dataset attached: later versions only link to its signals.</li></ol>
<h2>4. Results</h2><p>Look in the output folder <code>chagas/</code> (<code>chagas_subset/</code> for the subset).</p><table><tr><th>Item</th><th>Content</th></tr>
<tr><td>results.md</td><td>All main tables and the verdict on the candidate method</td></tr><tr><td>tables/</td><td>CSV tables for the thesis</td></tr>
<tr><td>figures/</td><td>ROC, precision-recall, calibration, SHAP and Integrated Gradients plots</td></tr><tr><td>audit/</td><td>Record counts, exclusions and splits</td></tr>
<tr><td>models/, predictions/</td><td>Trained models and saved scores</td></tr></table>
<h2>5. Common problems</h2><table><tr><th>Message</th><th>What to do</th></tr><tr><td>Name resolution or URL error</td><td>Turn Internet on</td></tr>
<tr><td>HTTP 429</td><td>Zenodo is limiting requests; the notebook waits and retries</td></tr><tr><td>MD5 mismatch</td><td>Run again; the damaged file was deleted</td></tr>
<tr><td>No GPU: deep models skipped</td><td>Turn the GPU on and continue as in section 3</td></tr></table>
<h2>6. Do not</h2><ul><li>Change models because of test-set scores.</li><li>Report specificity or AUC for SaMi-Trop: it has no negatives.</li><li>Describe the scores as a diagnosis.</li></ul>"""
out = root / "docs/pdf"
out.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as d:
    js = "const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();const p=await b.newPage();"
    for n, h in dict(pilot_research_report=report, kaggle_run_guide=guide).items():
        (Path(d) / f"{n}.html").write_text(h)
        js += (f"await p.goto('file://{d}/{n}.html');await p.pdf({{path:'{out}/{n}.pdf',format:'A4',margin:{{top:'18mm',bottom:'18mm',left:'17mm',right:'17mm'}},"
               "displayHeaderFooter:true,headerTemplate:'<span></span>',footerTemplate:'<div style=\"font-size:8px;width:100%;text-align:center\"><span class=pageNumber></span></div>'});")
    (Path(d) / "r.js").write_text(js + "await b.close()})()")
    subprocess.check_call(["node", f"{d}/r.js"])
