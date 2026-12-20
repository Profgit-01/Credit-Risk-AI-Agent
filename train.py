import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

CAT_COLS = [
    "MARITALSTATUS",
    "EDUCATION",
    "GENDER",
    "last_prod_enq2",
    "first_prod_enq2",
]
LEAKAGE_COLS = ["Credit_Score"]


def load_and_clean(data_dir: Path):
    """Load internal bank, CIBIL, and unseen datasets and remove -99999 sentinels."""
    a1 = pd.read_excel(data_dir / "Internal_Bank_Dataset.xlsx")
    a2 = pd.read_excel(data_dir / "External_Cibil_Dataset.xlsx")
    a3 = pd.read_excel(data_dir / "Unseen_Dataset.xlsx")

    df1 = a1.loc[a1["Age_Oldest_TL"] != -99999].copy()
    cols_to_drop = [c for c in a2.columns if (a2[c] == -99999).sum() > 10000]
    df2 = a2.drop(columns=cols_to_drop).copy()
    for col in df2.columns:
        df2 = df2.loc[df2[col] != -99999]

    df = pd.merge(df1, df2, how="inner", on="PROSPECTID")

    num_cols = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and c not in ["PROSPECTID", "Approved_Flag"] + LEAKAGE_COLS
        and c in a3.columns
    ]
    return df, a3, num_cols, CAT_COLS


def build_pipeline(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    """Single sklearn Pipeline safe for single-row FastAPI inference."""
    transformers = []
    if num_cols:
        transformers.append(
            ("num", SimpleImputer(strategy="median"), num_cols)
        )
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "ohe",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=4,
        learning_rate=0.1,
        max_depth=5,
        n_estimators=150,
        colsample_bytree=0.9,
        subsample=0.8,
        reg_alpha=10,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", model)])


def aggregate_raw_importances(
    pipeline: Pipeline, num_cols: list[str], cat_cols: list[str]
) -> pd.Series:
    """Map encoded feature importances back to original raw column names."""
    feat_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["classifier"].feature_importances_

    raw_scores = {c: 0.0 for c in num_cols + cat_cols}
    cat_cols_sorted = sorted(cat_cols, key=len, reverse=True)

    for fname, score in zip(feat_names, importances):
        if fname.startswith("num__"):
            raw_col = fname[len("num__") :]
            raw_scores[raw_col] += float(score)
        elif fname.startswith("cat__"):
            rest = fname[len("cat__") :]
            for c in cat_cols_sorted:
                if rest.startswith(f"{c}_"):
                    raw_scores[c] += float(score)
                    break

    return pd.Series(raw_scores).sort_values(ascending=False)


def evaluate(pipeline: Pipeline, X_tr, y_tr, X_te, y_te, class_names: list[str]) -> dict:
    tr_pred = pipeline.predict(X_tr)
    te_pred = pipeline.predict(X_te)
    te_proba = pipeline.predict_proba(X_te)
    report = classification_report(
        y_te, te_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    return {
        "train_accuracy": round(float(accuracy_score(y_tr, tr_pred)), 4),
        "test_accuracy": round(float(accuracy_score(y_te, te_pred)), 4),
        "test_log_loss": round(float(log_loss(y_te, te_proba)), 4),
        "per_class": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 4),
                "recall": round(float(report[cls]["recall"]), 4),
                "f1": round(float(report[cls]["f1-score"]), 4),
            }
            for cls in class_names
        },
    }


def extract_feature_metadata(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> dict:
    meta = {}
    for c in num_cols:
        meta[c] = {
            "type": "numeric",
            "min": float(df[c].min()),
            "median": float(df[c].median()),
            "max": float(df[c].max()),
        }
    for c in cat_cols:
        meta[c] = {
            "type": "categorical",
            "allowed_values": sorted(df[c].dropna().astype(str).unique().tolist()),
        }
    return meta


def to_native(record: dict) -> dict:
    out = {}
    for k, v in record.items():
        if isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = round(float(v), 4)
        else:
            out[k] = str(v)
    return out


def build_sample_applicants(
    pipeline: Pipeline,
    unseen_df: pd.DataFrame,
    X_test: pd.DataFrame,
    selected_features: list[str],
    class_names: list[str],
) -> list[dict]:
    """Create 5 anonymized demo payloads covering P1, P2, P3, P4, and a low-confidence case."""
    pool = unseen_df[selected_features].copy()
    probas = pipeline.predict_proba(pool)
    preds = [class_names[i] for i in np.argmax(probas, axis=1)]
    max_probs = np.max(probas, axis=1)

    fallback_pool = X_test[selected_features].copy()
    fb_probas = pipeline.predict_proba(fallback_pool)
    fb_preds = [class_names[i] for i in np.argmax(fb_probas, axis=1)]
    fb_max_probs = np.max(fb_probas, axis=1)

    labels = {
        "P1": "Prime Applicant (Expected P1 - Auto Approve)",
        "P2": "Standard Applicant (Expected P2 - Standard Approval)",
        "P3": "Borderline Applicant (Expected P3 - Mandatory Escalation)",
        "P4": "High-Risk Applicant (Expected P4 - Auto Reject)",
    }

    samples = []
    for tier in class_names:
        idxs = [i for i, p in enumerate(preds) if p == tier]
        if idxs:
            best_i = max(idxs, key=lambda i: max_probs[i])
            row = to_native(pool.iloc[best_i].to_dict())
            source = "unseen_anonymized"
        else:
            fb_idxs = [i for i, p in enumerate(fb_preds) if p == tier]
            best_i = max(fb_idxs, key=lambda i: fb_max_probs[i])
            row = to_native(fallback_pool.iloc[best_i].to_dict())
            source = "test_split_anonymized"

        samples.append(
            {
                "id": f"sample_{tier.lower()}",
                "label": labels[tier],
                "source": source,
                "payload": row,
            }
        )

    # 5th sample: non-P3 row with low confidence (<0.55) to demo the confidence guardrail
    low_conf_idxs = [
        i for i, (p, mp) in enumerate(zip(fb_preds, fb_max_probs)) if p != "P3" and mp < 0.58
    ]
    if low_conf_idxs:
        chosen = min(low_conf_idxs, key=lambda i: fb_max_probs[i])
        samples.append(
            {
                "id": "sample_ambiguous",
                "label": "Ambiguous Borderline Profile (Triggers Confidence Guardrail)",
                "source": "test_split_anonymized",
                "payload": to_native(fallback_pool.iloc[chosen].to_dict()),
            }
        )
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("/content/data"))
    parser.add_argument(
        "--out-dir", type=Path, default=Path("/content/credit-risk-ai-agent/artifacts")
    )
    parser.add_argument("--top-k", type=int, default=12)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading and cleaning datasets...")
    df, unseen_df, all_num, all_cat = load_and_clean(args.data_dir)
    all_features = all_num + all_cat
    print(f"Clean rows: {len(df)} | Candidate features: {len(all_features)}")

    le = LabelEncoder()
    y = le.fit_transform(df["Approved_Flag"])
    class_names = le.classes_.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        df[all_features], y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n1) Training full 42-feature baseline pipeline...")
    full_pipe = build_pipeline(all_num, all_cat)
    full_pipe.fit(X_train, y_train)
    full_metrics = evaluate(full_pipe, X_train, y_train, X_test, y_test, class_names)
    print(f"   Full 42-feature -> Train: {full_metrics['train_accuracy']} | Test: {full_metrics['test_accuracy']} | LogLoss: {full_metrics['test_log_loss']}")

    importances = aggregate_raw_importances(full_pipe, all_num, all_cat)
    top_features = importances.head(args.top_k).index.tolist()
    top_num = [c for c in top_features if c in all_num]
    top_cat = [c for c in top_features if c in all_cat]

    print(f"\n2) Training compact Top-{args.top_k} production pipeline...")
    compact_pipe = build_pipeline(top_num, top_cat)
    compact_pipe.fit(X_train[top_features], y_train)
    compact_metrics = evaluate(
        compact_pipe, X_train[top_features], y_train, X_test[top_features], y_test, class_names
    )
    print(f"   Top-{args.top_k} compact -> Train: {compact_metrics['train_accuracy']} | Test: {compact_metrics['test_accuracy']} | LogLoss: {compact_metrics['test_log_loss']}")

    print("\n=== TOP 12 SELECTED FEATURES ===")
    for rank, col in enumerate(top_features, 1):
        kind = "cat" if col in top_cat else "num"
        print(f"  {rank:2d}. {col:<28s} ({kind})  importance={importances[col]:.4f}")

    print("\n=== COMPACT MODEL PER-CLASS METRICS (TEST) ===")
    for cls, vals in compact_metrics["per_class"].items():
        print(f"  {cls}: precision={vals['precision']:.3f}  recall={vals['recall']:.3f}  f1={vals['f1']:.3f}")

    feature_meta = extract_feature_metadata(df, top_num, top_cat)
    bundle = {
        "pipeline": compact_pipe,
        "classes": class_names,
        "selected_features": top_features,
        "numeric_features": top_num,
        "categorical_features": top_cat,
        "feature_metadata": feature_meta,
        "versions": {
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "pandas": pd.__version__,
        },
    }
    joblib.dump(bundle, args.out_dir / "credit_pipeline.joblib")

    metrics_payload = {
        "dataset_rows": int(len(df)),
        "full_42_features": full_metrics,
        "compact_production_model": compact_metrics,
        "selected_features": top_features,
        "numeric_features": top_num,
        "categorical_features": top_cat,
        "feature_metadata": feature_meta,
        "versions": bundle["versions"],
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2))

    samples = build_sample_applicants(
        compact_pipe, unseen_df, X_test, top_features, class_names
    )
    (args.out_dir / "sample_applicants.json").write_text(json.dumps(samples, indent=2))

    print(f"\nSaved artifacts to {args.out_dir}:")
    print("  - credit_pipeline.joblib")
    print("  - metrics.json")
    print(f"  - sample_applicants.json ({len(samples)} profiles)")
    print(f"Library versions: {bundle['versions']}")


if __name__ == "__main__":
    main()
