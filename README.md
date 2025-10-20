# 📈 AutoML Student Performance — VS Code (Python 3.12) — Large Dataset

Medium-size AutoML project using **LazyPredict + Optuna** with a **120-row academic dataset** for higher accuracy.

## 🔧 Setup (VS Code)
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## 🧪 What you'll see
- LazyPredict leaderboard (top 10 printed)
- Optuna tuning logs
- Final scores, typically **R² ≈ 0.9+** on this dataset
- Files saved: `best_model.pkl`, `results_plot.png`

**Author:** Bhuvan
