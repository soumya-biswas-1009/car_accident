"""Packs chagas_ecg/ into one self-contained Kaggle notebook. Rerun after changing the package."""
from pathlib import Path

import nbformat as nb

root = Path(__file__).parents[1]
md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
cells = [
    md("""# ECG-based Chagas risk prioritisation: CODE-15% and SaMi-Trop

**Research screening experiment. Not a medical diagnostic system.**

**How to run**
1. *Settings*: Internet **On**. First session: accelerator **None** (download, audit, feature models).
2. First test: keep `MODE = "synthetic"` (a few minutes). Then `MODE = "subset"`, then `MODE = "full"`.
3. Use **Save Version → Save & Run All**. The run stops itself before Kaggle's time limit.
4. If the last line says `INCOMPLETE`: turn that version's output into a Kaggle Dataset, attach it as input, and save a
   new version. Finished work is reused. Turn the **GPU on** once the message says only deep models are missing.
   Keep the first dataset attached: later versions only link to its signals.

If you already have the raw files as a Kaggle Dataset, attach it: they are found by name and not downloaded."""),
    code('MODE = "synthetic"   # "synthetic" = software test, "subset" = 2 of 18 CODE-15% parts, "full" = all parts'),
    code("import importlib.util, subprocess, sys\n"
         "need = {'lightgbm': 'lightgbm', 'xgboost': 'xgboost', 'pywt': 'PyWavelets', 'h5py': 'h5py', 'pyarrow': 'pyarrow'}\n"
         "miss = [p for m, p in need.items() if importlib.util.find_spec(m) is None]\n"
         "if miss:\n    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *miss])\n"
         "from pathlib import Path\nPath('chagas_ecg').mkdir(exist_ok=True)"),
    md("## Source code\nThe next cells write the package to disk."),
]
for n in ["__init__", "config", "synthetic", "data", "features", "metrics", "classical", "deep", "analysis", "run"]:
    cells.append(code(f"%%writefile chagas_ecg/{n}.py\n" + (root / f"chagas_ecg/{n}.py").read_text().rstrip()))
cells += [
    md("## Run"),
    code("""import sys
sys.path.insert(0, '.')
from chagas_ecg.config import Config
from chagas_ecg.run import run, quick
if MODE == "synthetic":
    from chagas_ecg.synthetic import make
    cfg = quick(work_dir="chagas_synthetic", scratch_dir="chagas_synthetic/scratch")
    cfg.dir().joinpath("SYNTHETIC").touch()
    cfg.input_dirs = [str(make("chagas_synthetic/raw"))]
elif MODE == "subset":
    cfg = Config(work_dir=Config().work_dir + "_subset", parts=[0, 1], seeds=[0])
elif MODE == "full":
    cfg = Config()
else:
    raise ValueError(MODE)
status = run(cfg)
print(status)"""),
    md("## Results"),
    code("""from IPython.display import Image, Markdown, display
for f in ["audit/dataset_audit.md", "results.md"]:
    if (cfg.work / f).exists():
        display(Markdown((cfg.work / f).read_text()))
for f in sorted((cfg.work / "figures").glob("*.png")):
    display(Image(str(f)))
print(status)"""),
]
for i, c in enumerate(cells):
    c["id"] = f"c{i:02d}"
book = nb.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nb.validate(book)
(root / "kaggle").mkdir(exist_ok=True)
nb.write(book, root / "kaggle" / "chagas_ecg_kaggle.ipynb")
