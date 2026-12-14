# PolypVision Studio FINAL
Research only; not for clinical diagnosis. Keep original notebook and README.

## Run (Windows PowerShell)
Copy this package into the existing repository. Keep weights/ with the four original checkpoints. Do not commit weights or .venv.
```
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Dataset: https://datasets.simula.no/kvasir-seg/ . Use matching image/mask names. Original notebook split: 700/150/150, seed 42. Analytics uses recorded direct evaluation outputs and 10 epoch logs, not a fresh test run. U-Net BCE summary discrepancy must be resolved by the team. Single-image Studio metrics are computed at original image resolution; notebook test metrics at 256×256. Failure inspection uses 256×256, exploratory 5% small-polyp cutoff and 3-pixel boundary band; visual review is needed for unclear boundaries. Worst examples are original notebook figure.

## Delivery checklist
Test Studio, Compare, CSV, Analytics, Failure Analysis; confirm notebook discrepancy; verify small-polyp and unclear-boundary examples with team; review git status; commit UI files on feature/web-interface and push; open PR to main. Share weights separately. Do not overwrite team notebook.
