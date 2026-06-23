# PetPal ML API — Setup Guide

## What this is
A Flask-based Python API that serves a **Logistic Regression** model predicting
whether a pet is likely to be adopted, based on species, age, and number of favorites.

Used by `bi_dashboard.html` → Predictor tab.

---

## Quick Start (local development)

```bash
# 1. Go to this folder
cd ml_api

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the API
python app.py
# → Running on http://localhost:5000
```

---

## Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| GET | `/health` | Check if API is running |
| POST | `/predict` | Single pet prediction |
| POST | `/predict_batch` | Predict for many pets |
| GET | `/model_info` | Model details & accuracy |

### POST `/predict` — example
```json
// Request
{ "species": "Dog", "age_months": 12, "favorites": 3 }

// Response
{
  "adopted": 1,
  "probability": 0.8732,
  "label": "High Likelihood"
}
```

---

## Connecting to your PHP website

In `bi_dashboard.html`, change line:
```js
const ML_API = 'http://localhost:5000';
```
to your deployed URL (e.g., `https://your-server.com:5000`).

---

## Jupyter Notebook

Open `PetPal_BI_Analysis.ipynb` in Jupyter to see:
- Data exploration & visualizations
- Pearson correlation analysis (heatmap, scatter)
- Logistic regression training + confusion matrix
- Feature importance chart

```bash
pip install jupyter
jupyter notebook PetPal_BI_Analysis.ipynb
```

---

## Deploying to a free server (optional)

Options: **Render.com** (free tier), **Railway.app**, or **PythonAnywhere**.

For Render:
1. Push `ml_api/` folder to GitHub
2. Create new Web Service → select repo
3. Build command: `pip install -r requirements.txt`
4. Start command: `python app.py`
5. Copy the URL into `bi_dashboard.html`
