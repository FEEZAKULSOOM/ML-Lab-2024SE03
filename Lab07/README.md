# PakMotor Estimate · Used Car Price Predictor

**Live App:** https://pakmotor-estimate.vercel.app/

Full-stack used car price estimator powered by a `joblib`-saved multiple linear regression model and FastAPI backend:

- `train_and_save.py` — Trains the model on `pakistan_used_cars_clean.csv` (2005–2018 Cash listings, 80/20 train/test split, `random_state=42`, `drop_first=True`) and saves `artifacts/model_joblib.joblib` via `joblib.dump`.
- `api/index.py` — FastAPI backend loading the `joblib` model and serving `/api/health`, `/api/predict`, and the frontend.
- `frontend/index.html`, `frontend/styles.css`, `frontend/app.js` — **PakMotor Estimate** interface featuring a scenic dark backdrop, neon-emerald glassmorphism cards, and an instant price estimator.

## Running Locally
```bash
py train_and_save.py
py -m uvicorn api.index:app --reload
