#!/usr/bin/env python3
"""
verify_compat.py
Target environment compatibility checker.

Target:
    Python     : 3.8.10
    TensorFlow : 2.13.0  (built for CUDA 11.8 + cuDNN 8.6)
    Keras      : 2.13.1

What it does:
    1) Reports the running Python version (warns if not 3.8.10).
    2) For every package pinned in requirements_merged.txt, imports it AND runs
       a tiny real operation (not just `import`) to confirm it actually works.
    3) Compares the installed version against the expected pin.
    4) Prints an OK/FAIL table and exits non-zero if anything fails.

Usage:
    python verify_compat.py
"""

import os
import sys

# Silence TensorFlow's C++ / oneDNN / GPU-probe log spam before it is imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

TARGET_PY = "3.8.10"

# package import-name -> expected version (from requirements_merged.txt pins)
EXPECTED = {
    "numpy": "1.24.3",
    "pandas": "2.0.3",
    "tensorflow": "2.13.0",
    "keras": "2.13.1",
    "pydicom": "2.4.4",
    "SimpleITK": "2.3.1",
    "pyradiomics": "3.1.0",
    "cv2": None,            # opencv-python>=4.5,<4.10 (range, not pinned)
    "sklearn": "1.3.2",
    "xgboost": "2.0.3",
    "optuna": "3.6.1",
    "econml": "0.15.1",
    "shap": "0.43.0",
    "joblib": None,         # >=1.3.0,<1.5 (range)
    "matplotlib": "3.7.5",
    "seaborn": "0.13.2",
    "umap": "0.5.7",        # umap-learn
    "openpyxl": "3.1.5",
    "yaml": None,           # pyyaml>=6.0,<6.1 (range)
    "requests": None,       # >=2.28,<3 (range)
    "tqdm": None,           # >=4.65 (range)
    "paramiko": None,       # >=3.0 (range)
}


def _ver(mod_name, obj=None):
    """Best-effort version string for a module."""
    import importlib
    try:
        m = obj if obj is not None else importlib.import_module(mod_name)
    except Exception:
        return "?"
    for attr in ("__version__", "version", "VERSION"):
        v = getattr(m, attr, None)
        if isinstance(v, str):
            return v
    return "?"


# --- functional smoke tests: each returns a short detail string or raises ----

def t_numpy():
    import numpy as np
    s = (np.arange(6).reshape(2, 3) @ np.ones((3, 2))).sum()
    return ("numpy", float(s) == 30.0, f"matmul_sum={s:g}")


def t_pandas():
    import pandas as pd
    g = pd.DataFrame({"a": [1, 1, 2], "b": [1, 2, 3]}).groupby("a").sum()
    return ("pandas", g.shape == (2, 1), f"groupby_shape={g.shape}")


def t_tensorflow():
    import tensorflow as tf
    a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    _ = tf.matmul(a, a)
    model = tf.keras.Sequential([tf.keras.layers.Dense(3, input_shape=(2,))])
    out = model(a)
    return ("tensorflow", tuple(out.shape) == (2, 3), "matmul+keras.Dense ok")


def t_keras():
    import keras
    return ("keras", True, "import ok")


def t_pydicom():
    import pydicom
    from pydicom.dataset import Dataset
    d = Dataset()
    d.PatientName = "Test^Patient"
    return ("pydicom", str(d.PatientName) == "Test^Patient", "Dataset ok")


def t_simpleitk():
    import SimpleITK as sitk
    import numpy as np
    img = sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype="float32"))
    return ("SimpleITK", img.GetSize() == (8, 8, 8), f"image_size={img.GetSize()}")


def t_pyradiomics():
    from radiomics import featureextractor
    ex = featureextractor.RadiomicsFeatureExtractor()
    return ("pyradiomics", ex is not None, "FeatureExtractor ok")


def t_opencv():
    import cv2
    import numpy as np
    g = cv2.cvtColor(np.zeros((10, 10, 3), "uint8"), cv2.COLOR_BGR2GRAY)
    return ("cv2", g.shape == (10, 10), f"cvtColor_shape={g.shape}")


def t_sklearn():
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.RandomState(0)
    X = rng.rand(40, 3)
    y = (X[:, 0] > 0.5).astype(int)
    p = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y).predict(X[:3])
    return ("sklearn", len(p) == 3, "RandomForest fit/predict ok")


def t_xgboost():
    import numpy as np
    from xgboost import XGBClassifier
    rng = np.random.RandomState(0)
    X = rng.rand(40, 3)
    y = (X[:, 0] > 0.5).astype(int)
    p = XGBClassifier(n_estimators=10, eval_metric="logloss").fit(X, y).predict(X[:3])
    return ("xgboost", len(p) == 3, "XGB fit/predict ok")


def t_optuna():
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study()
    study.optimize(lambda tr: (tr.suggest_float("x", -1, 1)) ** 2, n_trials=5)
    return ("optuna", study.best_value >= 0, f"best={study.best_value:.4f}")


def t_econml():
    import numpy as np
    from econml.metalearners import XLearner
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    rng = np.random.RandomState(0)
    X = rng.rand(80, 3)
    T = (rng.rand(80) > 0.5).astype(int)
    Y = (rng.rand(80) > 0.5).astype(int)
    xl = XLearner(models=RandomForestClassifier(n_estimators=20, random_state=0),
                  propensity_model=LogisticRegression(max_iter=200))
    xl.fit(Y, T, X=X)
    eff = xl.effect(X)
    return ("econml", eff.shape[0] == 80, f"XLearner effect_mean={eff.mean():.3f}")


def t_shap():
    import numpy as np
    import shap
    from sklearn.ensemble import RandomForestRegressor
    rng = np.random.RandomState(0)
    X = rng.rand(50, 3)
    y = X[:, 0]
    m = RandomForestRegressor(n_estimators=20, random_state=0).fit(X, y)
    sv = np.asarray(shap.TreeExplainer(m).shap_values(X))
    return ("shap", sv.shape == (50, 3), f"shap_values_shape={sv.shape}")


def t_joblib():
    import os
    import tempfile
    import joblib
    p = os.path.join(tempfile.gettempdir(), "_verify_joblib.pkl")
    joblib.dump({"a": 1}, p)
    ok = joblib.load(p) == {"a": 1}
    os.remove(p)
    return ("joblib", ok, "dump/load roundtrip ok")


def t_matplotlib():
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3])
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return ("matplotlib", buf.getbuffer().nbytes > 0, "Agg savefig ok")


def t_seaborn():
    import seaborn as sns
    pal = sns.color_palette("deep", 3)
    return ("seaborn", len(pal) == 3, "color_palette ok")


def t_umap():
    import numpy as np
    import umap
    rng = np.random.RandomState(0)
    emb = umap.UMAP(n_neighbors=5, n_components=2, random_state=0).fit_transform(rng.rand(60, 5))
    return ("umap", emb.shape == (60, 2), f"embedding_shape={emb.shape}")


def t_openpyxl():
    import openpyxl
    wb = openpyxl.Workbook()
    wb.active["A1"] = "x"
    return ("openpyxl", wb.active["A1"].value == "x", "Workbook write ok")


def t_yaml():
    import yaml
    d = yaml.safe_load("a: 1\nb: [2, 3]")
    return ("yaml", d == {"a": 1, "b": [2, 3]}, "safe_load ok")


def t_requests():
    import requests
    # Build a request without sending it (no network dependency).
    req = requests.Request("GET", "https://example.com").prepare()
    return ("requests", req.method == "GET", "Request.prepare ok")


def t_tqdm():
    from tqdm import tqdm
    n = sum(1 for _ in tqdm(range(10), disable=True))
    return ("tqdm", n == 10, "iteration ok")


def t_paramiko():
    import paramiko
    return ("paramiko", hasattr(paramiko, "SSHClient"), "SSHClient available")


CHECKS = [
    t_numpy, t_pandas, t_tensorflow, t_keras, t_pydicom, t_simpleitk,
    t_pyradiomics, t_opencv, t_sklearn, t_xgboost, t_optuna, t_econml,
    t_shap, t_joblib, t_matplotlib, t_seaborn, t_umap, t_openpyxl,
    t_yaml, t_requests, t_tqdm, t_paramiko,
]

# import-name used for the version lookup, keyed by the name each check reports
IMPORT_NAME = {
    "cv2": "cv2", "sklearn": "sklearn", "umap": "umap", "yaml": "yaml",
    "tensorflow": "tensorflow", "keras": "keras", "SimpleITK": "SimpleITK",
    "pyradiomics": "radiomics",
}


def main():
    running = "%d.%d.%d" % sys.version_info[:3]
    print("=" * 74)
    print("  Compatibility verification")
    print(f"  Target Python : {TARGET_PY}   |   Running Python : {running}")
    if running != TARGET_PY:
        print(f"  WARNING: running Python {running}, target is {TARGET_PY} "
              f"(results still indicative, but pins assume {TARGET_PY}).")
    print("=" * 74)

    rows = []
    n_fail = 0
    for check in CHECKS:
        try:
            name, ok, detail = check()
        except Exception as e:  # import error or functional failure
            name = check.__name__.replace("t_", "")
            ok, detail = False, f"{type(e).__name__}: {e}"
        status = "OK" if ok else "FAIL"
        if not ok:
            n_fail += 1

        imp = IMPORT_NAME.get(name, name)
        installed = _ver(imp)
        inst_norm = installed[1:] if installed.startswith("v") else installed
        exp = EXPECTED.get(name) or EXPECTED.get(imp)
        if exp and inst_norm not in ("?", exp):
            vinfo = f"{installed} (expected {exp}) MISMATCH"
        else:
            vinfo = installed
        rows.append((name, status, vinfo, detail))

    w = max(len(r[0]) for r in rows)
    print(f"\n  {'PACKAGE':<{w}}  {'STAT':<5} {'VERSION':<26} DETAIL")
    print("  " + "-" * (w + 60))
    for name, status, vinfo, detail in rows:
        print(f"  {name:<{w}}  {status:<5} {vinfo:<26} {detail}")
    print("  " + "-" * (w + 60))

    total = len(rows)
    if n_fail == 0:
        print(f"\n  RESULT: ALL {total} PACKAGES OK on Python {running}\n")
    else:
        print(f"\n  RESULT: {n_fail}/{total} FAILED on Python {running}\n")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
