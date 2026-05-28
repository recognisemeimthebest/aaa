# Environment compatibility check

Verifies that `requirements_merged.txt` installs and **actually runs** on the
target environment:

| Component  | Version |
|------------|---------|
| OS         | Ubuntu 20.04 |
| Python     | 3.8.10 |
| CUDA       | 11.8.89 |
| TensorFlow | 2.13.0 (CUDA 11.8 + cuDNN 8.6 build) |
| Keras      | 2.13.1 |

## Files

- `requirements_merged.txt` — the pinned dependency set for the target env.
- `verify_compat.py` — imports every pinned package **and runs a tiny real
  operation** for each (not just `import`), prints an OK/FAIL table, and exits
  non-zero if anything fails.

## Setup

```bash
# 1) create the exact Python
conda create -n py38 python=3.8.10 -y
conda activate py38

# 2) install the pinned dependencies
pip install -r requirements_merged.txt

# 3) (optional) PyTorch is installed separately with the CUDA 11.8 wheel:
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118
```

## Run the check

```bash
python verify_compat.py
```

Exit code is `0` when all packages pass, `1` otherwise — so it can be used in
CI or a deployment gate.

Example output (Python 3.8.10):

```
  PACKAGE      STAT  VERSION       DETAIL
  numpy        OK    1.24.3        matmul_sum=30
  tensorflow   OK    2.13.0        matmul+keras.Dense ok
  keras        OK    2.13.1        import ok
  econml       OK    0.15.1        XLearner effect_mean=...
  ...
  RESULT: ALL 22 PACKAGES OK on Python 3.8.10
```

## Notes

- `verify_compat.py` warns (but still runs) if the running Python is not exactly
  3.8.10, since several pins assume 3.8.
- TensorFlow loads in CPU mode on machines without GPU drivers; that is an
  environment condition, not a package problem. GPU use requires the matching
  system CUDA 11.8 / cuDNN 8.6.
- `typing-extensions` resolves to 4.5.0, which satisfies TensorFlow 2.13's
  `<4.6` constraint. PyTorch is kept out of `requirements_merged.txt` and
  installed separately (PyTorch 2.2+ would force `typing-extensions>=4.8` and
  break TF 2.13).
