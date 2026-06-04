# 🏭 AI-Based Soft Sensor for SO₂ Conversion Rate Prediction

![Status](https://img.shields.io/badge/Status-Production_Ready-00e676?style=flat-square)
![Host](https://img.shields.io/badge/Host-OCP_Safi-005A3C?style=flat-square)
![School](https://img.shields.io/badge/School-ENSAH-141E28?style=flat-square)

This repository contains the source code and artifacts for the **Final Year Project (PFE)** by **Aissam LAKHYARI**. The project was conducted at **OCP Safi (SP3 Plant)** and focuses on developing a real-time machine learning soft sensor to predict the SO₂ → SO₃ conversion efficiency ($\eta$) in a 4-bed V₂O₅ catalytic converter.

---

## 📌 Context & Problem Statement

The conversion efficiency in the SP3 sulfuric acid plant cannot be measured directly in real-time because physical sensors cannot withstand the ~1050°C temperatures near the furnace. Traditionally, this is calculated manually via stoichiometric mass balance, causing delays in process control. 

This project solves this industrial challenge by replacing manual calculations with an **AI-driven Soft Sensor**. The model predicts $\eta$ instantly using 14 real-time SCADA thermodynamic and kinetic readings, ensuring the plant operates safely above the legal threshold of $\eta \ge 99.7\%$ and preventing massive sulfur loss and environmental fines.

## 🧠 Machine Learning Architecture

* **Data Engineering:** Two temporal pipelines processing a **6-Hour dataset** and a **Daily average dataset**, featuring a rigorous 4-stage cleaning process (Physical Clipping → Guardrails → Plausibility → Steady-State filtering).
* **Feature Engineering:** Extraction of advanced thermodynamic features (pressure ratios, thermal gradients) and kinetic features (SO₂ load, Arrhenius proxy).
* **Stacking Ensemble Model:** 
  * **Base Learners:** XGBoost, LightGBM, ExtraTrees, and MLP Neural Network.
  * **Meta-Learner:** Ridge Regression (initialized with Non-Negative Least Squares).
  * **Hyperparameter Optimization:** 300 trials via Optuna with 5-fold Out-of-Fold cross-validation to prevent data leakage.
* **Explainability:** True Ensemble-Aware SHAP feature attribution (calculating exact Shapley values weighted by the meta-learner coefficients for real-time XAI).

## ⚙️ MLOps & Deployment Stack

The system is built for industrial robustness with a complete end-to-end MLOps architecture:

* **Pipeline Orchestration:** ZenML
* **Experiment Tracking & Model Registry:** MLflow
* **Automated Retraining:** Airflow (Weekly automated DAG)
* **Backend API:** Flask REST API
* **Frontend Interface:** React + Vite real-time monitoring dashboard
* **Containerization:** Docker & Docker Compose

---

## 🚀 How to Run the Project

### Option A: Full Stack via Docker (Recommended)

This is the easiest and most robust way to launch both the Flask backend API and the React frontend dashboard.

```bash
# Build and start the containers in detached mode
docker compose up --build -d
```

* **Frontend Dashboard:** [http://localhost:80](http://localhost:80)
* **Flask API:** [http://localhost:5000](http://localhost:5000)

To stop the stack:
```bash
docker compose down
```

### Option B: Development Mode (Without Docker)

You will need **Node.js (≥ 20.19)** and **Python (≥ 3.10)** installed.

**1. Start the Flask Backend:**
```bash
# Install Python dependencies
pip install -r requirements.txt

# Run the Flask app
python app.py
```

**2. Start the React Frontend (in a new terminal):**
```bash
cd frontend

# Install Node modules
npm install

# Start the Vite development server
npm run dev
```

---

## 📊 MLOps Tooling

**MLflow UI (Experiment Tracking & Model Registry):**
```bash
mlflow ui --port 5001
```
*Access at:* [http://localhost:5001](http://localhost:5001)

**Apache Airflow (Automated Retraining):**
```bash
# Initialize DB (first time only)
docker compose -f airflow-docker-compose.yml up airflow-init

# Start Airflow stack
docker compose -f airflow-docker-compose.yml up -d
```
*Access at:* [http://localhost:8080](http://localhost:8080) (Login: `airflow` / `airflow`)

---

## 📂 Project Structure

```text
C:\Users\issam\Downloads\pfe_project\
  ├── frontend/             # React/Vite real-time monitoring dashboard
  ├── mlops/                # ZenML pipeline steps and definitions
  ├── dags/                 # Airflow DAGs for automated model retraining
  ├── pfe_presentation/     # LaTeX Beamer presentation for defense (29 slides)
  ├── latex_report_code/    # Full LaTeX technical report source code
  ├── config/               # Configuration files
  ├── plugins/              # Airflow custom plugins
  ├── app.py                # Main Flask backend application for inference & diagnostics
  ├── advanced_ensemble_v7.py # Training script for the 6H horizon model
  ├── retrain_daily_v6style.py # Training script for the Daily horizon model
  └── docker-compose.yml    # Docker composition for main deployment
```

---

## 👨‍🎓 Author

* **Aissam LAKHYARI**
* **Major:** Digital Transformation & Artificial Intelligence
* **Institution:** National School of Applied Sciences — Al Hoceima (ENSAH)
* **Academic Year:** 2025–2026
* **Host Company:** OCP Safi

> *Developed as part of a Final Year Project (Projet de Fin d'Études).*
