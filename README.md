# FinGuard AI: Real-Time UPI & Digital Transaction Fraud Detection System

Real-time UPI fraud and mule-ring detection system built for **Samsung Innovation Campus (AI & ML)**, combining **point-in-time behavioral features**, **graph network analysis (Louvain + PageRank + GraphSAGE)**, **cost-sensitive INR thresholding**, **PSI/KS drift monitoring**, **SHAP explainability**, and **FastAPI + Streamlit** deployment.

## Quick Start
```bash
pip install -r requirements.txt
python run_pipeline.py --users 50000 --txns 2000000
```

## Serve API & Dashboard
```bash
uvicorn src.serving.api:app --host 0.0.0.0 --port 8000
streamlit run src/serving/dashboard.py
```

## Docker
```bash
docker build -t finguard-ai .
docker run -p 8000:8000 finguard-ai
```
