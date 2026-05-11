# DisasterAI — Hybrid ML Disaster Prediction System

> **B.Tech CSE Academic Project** — Django + Scikit-learn ML application for disaster risk prediction

---

## Features

- **3 Disaster Modules**: Flood (Random Forest), Earthquake (SVM), Wildfire (Gradient Boosting)
- **5 Algorithms**: Random Forest, SVM, Gradient Boosting, Decision Tree, Logistic Regression
- **Performance Metrics**: Accuracy, Precision, Recall, F1-Score
- **Visual Confusion Matrix**: Canvas-rendered heatmap
- **Feature Importance Charts**: Horizontal bar charts
- **Model Comparison**: Bar chart, Line chart, Pie chart
- **Data Explorer**: Dataset statistics with visualizations
- **Real-time Prediction**: AJAX-based prediction with probability bars
- **Admin Panel**: `/admin/` — credentials: `admin / admin123`

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run migrations
python manage.py migrate

# 3. Start server
python manage.py runserver

# 4. Open browser
http://127.0.0.1:8000
```

> **Note**: Models are pre-trained and included in `/models_saved/`. No need to retrain.

---

## Model Performance (Pre-trained)

| Disaster | Algorithm | Accuracy |
|---|---|---|
| Flood | Random Forest | **99.50%** |
| Earthquake | Support Vector Machine | **93.00%** |
| Wildfire | Gradient Boosting | **100.00%** |

---

## Project Structure

```
disaster_management/
├── dataset/              # CSV datasets (flood, earthquake, wildfire)
├── models_saved/         # Pre-trained .pkl model files
├── disaster_app/
│   ├── ml_engine.py      # Core ML training & prediction logic
│   ├── views.py          # Django views
│   ├── models.py         # Database models
│   └── templates/        # HTML templates
├── templates/
│   └── base.html         # Base template
├── manage.py
└── requirements.txt
```

---

## URLs

| URL | Description |
|---|---|
| `/` | Home dashboard |
| `/data/?type=flood` | Data Explorer |
| `/train/` | Train models |
| `/metrics/` | All model metrics |
| `/compare/` | Model comparison charts |
| `/predict/` | Prediction interface |
| `/admin/` | Django admin panel |

---

## Technologies

- **Backend**: Django 4.2, Python 3.x
- **ML**: Scikit-learn (RandomForest, SVM, GradientBoosting)
- **Frontend**: Bootstrap 5, Chart.js, Vanilla JS
- **DB**: SQLite
- **Data**: Pandas, NumPy

---

*Lingaya's Institute of Management and Technology — B.Tech CSE*
