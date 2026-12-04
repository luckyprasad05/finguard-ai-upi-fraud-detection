"""
End-to-End Pipeline Runner:
1. Simulates 50K users & 2M transactions (configurable via CLI)
2. Builds causal behavioral + historical graph features
3. Trains Tabular LightGBM, Hybrid LightGBM, and Isolation Forest
4. Evaluates PR-AUC, F2, Recall@90%Prec, optimizes INR cost thresholds, and logs PSI drift.
"""

import argparse
from pathlib import Path
import pandas as pd

from src.data.simulator import run_simulation
from src.features.behavioral import build_behavioral_features
from src.features.graph_features import build_transaction_graph, extract_node_graph_features, attach_graph_features
from src.models.train_lgbm import TABULAR_FEATURES, GRAPH_FEATURES, time_based_split, train_lightgbm
from src.models.train_anomaly import train_isolation_forest
from src.evaluation.metrics import evaluate_model, build_ablation_table
from src.evaluation.cost_tuning import optimize_thresholds
from src.evaluation.drift_monitor import monitor_feature_drift


def main(users: int, txns: int):
    Path("artifacts").mkdir(exist_ok=True)
    run_simulation(users, txns, "data/raw")

    df = pd.read_parquet("data/raw/upi_transactions.parquet")
    df_users = pd.read_parquet("data/raw/users.parquet")

    print("Building behavioral features...")
    df = build_behavioral_features(df, df_users)

    train_raw, val_raw, test_raw = time_based_split(df)
    print(f"Split sizes -> Train: {len(train_raw):,} | Val: {len(val_raw):,} | Test: {len(test_raw):,}")

    # Build graph strictly on training window to prevent leakage
    G_train = build_transaction_graph(train_raw)
    fraud_nodes = set(train_raw.loc[train_raw["is_fraud"] == 1, "receiver_id"].astype(int))
    node_feats = extract_node_graph_features(G_train, fraud_nodes)

    train_df = attach_graph_features(train_raw, node_feats)
    val_df = attach_graph_features(val_raw, node_feats)
    test_df = attach_graph_features(test_raw, node_feats)

    # 1. Tabular LightGBM
    lgbm_tab = train_lightgbm(train_df, val_df, TABULAR_FEATURES, "artifacts/lgbm_tabular.joblib")
    p_tab = lgbm_tab.predict_proba(test_df[TABULAR_FEATURES])[:, 1]

    # 2. Hybrid (Tabular + Graph) LightGBM
    hybrid_cols = TABULAR_FEATURES + GRAPH_FEATURES
    lgbm_hyb = train_lightgbm(train_df, val_df, hybrid_cols, "artifacts/lgbm_hybrid.joblib")
    p_hyb = lgbm_hyb.predict_proba(test_df[hybrid_cols])[:, 1]

    # 3. Isolation Forest
    X_legit = train_df.loc[train_df["is_fraud"] == 0, TABULAR_FEATURES].to_numpy()
    iso = train_isolation_forest(X_legit)
    p_iso = (-iso.score_samples(test_df[TABULAR_FEATURES].to_numpy())).clip(0, 1)

    ablation = build_ablation_table([
        evaluate_model("LightGBM (Tabular)", test_df["is_fraud"].to_numpy(), p_tab),
        evaluate_model("LightGBM (Hybrid + Graph)", test_df["is_fraud"].to_numpy(), p_hyb),
        evaluate_model("Isolation Forest", test_df["is_fraud"].to_numpy(), p_iso),
    ])
    print("\n=== Model Ablation Study (Time-Split Test) ===")
    print(ablation.to_string(index=False))

    cost_opt = optimize_thresholds(test_df["is_fraud"].to_numpy(), p_hyb, test_df["amount"].to_numpy())
    print("\n=== Cost-Sensitive Thresholds (INR) ===", cost_opt)

    drift = monitor_feature_drift(train_df, test_df, ["log_amount", "amount_to_avg_ratio", "vel_1h", "is_device_change"])
    print("\n=== Feature Drift Report (Train vs Test) ===")
    print(drift.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=50_000)
    parser.add_argument("--txns", type=int, default=2_000_000)
    args = parser.parse_args()
    main(args.users, args.txns)
