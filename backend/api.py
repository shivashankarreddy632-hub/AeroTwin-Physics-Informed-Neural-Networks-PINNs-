from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

ROOT = Path(__file__).resolve().parent.parent
DATA_DIRS = [ROOT / "data" / "raw", ROOT / "backend" / "data" / "raw"]
RESULTS_DIR = ROOT / "backend" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

VALID_KINDS = ("IR", "PIV", "Anemometry")
SUPPORTED_EXTS = {".csv", ".tsv", ".txt", ".dat", ".json", ".parquet", ".xlsx"}

app = FastAPI(title="AeroTwin Research API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _find_dataset_files(kind: str) -> list[Path]:
    files: list[Path] = []
    for base in DATA_DIRS:
        target = base / kind
        if target.exists() and target.is_dir():
            for p in sorted(target.rglob("*")):
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS and p.name != ".gitkeep":
                    files.append(p)
    return files


def _read_tabular(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext in {".tsv", ".txt", ".dat"}:
        try:
            return pd.read_csv(path, sep=None, engine="python")
        except Exception:
            return pd.read_csv(path, delim_whitespace=True)
    if ext == ".json":
        return pd.read_json(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext == ".xlsx":
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file format: {ext}")


def _synthetic_dataset(kind: str) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 1500
    x_d = rng.uniform(0.0, 20.0, n)
    y_d = rng.uniform(-3.0, 3.0, n)
    blowing_ratio = rng.choice([0.5, 1.0, 1.5, 2.0], size=n)

    if kind == "IR":
        # Three-hole flat-plate film-cooling effectiveness & surface temperature.
        holes = np.exp(-((y_d + 1.5) ** 2) / 0.45) + np.exp(-(y_d ** 2) / 0.45) + np.exp(-((y_d - 1.5) ** 2) / 0.45)
        decay = np.exp(-0.08 * x_d / np.maximum(blowing_ratio, 0.2))
        eta = np.clip(0.68 * holes * decay / (1.0 + 0.15 * np.abs(blowing_ratio - 1.0)), 0.02, 0.95)
        t_inf, t_cool = 340.0, 295.0
        temp_k = t_inf - eta * (t_inf - t_cool) + rng.normal(0.0, 0.05, n)
        return pd.DataFrame({
            "x_over_D": np.round(x_d, 4),
            "y_over_D": np.round(y_d, 4),
            "blowing_ratio": blowing_ratio,
            "effectiveness_eta": np.round(eta, 5),
            "surface_temp_K": np.round(temp_k, 4),
        })

    if kind == "PIV":
        z_d = rng.uniform(0.05, 2.5, n)
        u_inf = 20.0
        u_mean = u_inf * (1.0 - 0.35 * np.exp(-z_d * 1.4)) + 1.5 * blowing_ratio * np.exp(-(y_d ** 2) / 0.8)
        v_mean = 0.4 * blowing_ratio * np.exp(-0.15 * x_d) * np.sin(y_d)
        tke = 0.12 * (u_inf ** 2) * np.exp(-0.1 * x_d) * np.exp(-z_d)
        return pd.DataFrame({
            "x_over_D": np.round(x_d, 4),
            "y_over_D": np.round(y_d, 4),
            "z_over_D": np.round(z_d, 4),
            "blowing_ratio": blowing_ratio,
            "U_mean_mps": np.round(u_mean, 4),
            "V_mean_mps": np.round(v_mean, 4),
            "TKE_m2s2": np.round(tke, 4),
        })

    # Anemometry
    t_s = np.linspace(0.0, 15.0, n)
    u_inst = 20.0 + 1.8 * np.sin(2.0 * np.pi * 0.5 * t_s) + rng.normal(0.0, 0.35, n)
    turbulence_intensity = np.abs(u_inst - 20.0) / 20.0 * 100.0
    temp_flow_k = 338.5 - 2.0 * blowing_ratio + rng.normal(0.0, 0.15, n)
    return pd.DataFrame({
        "time_s": np.round(t_s, 4),
        "blowing_ratio": blowing_ratio,
        "U_inst_mps": np.round(u_inst, 4),
        "turbulence_intensity_pct": np.round(turbulence_intensity, 4),
        "flow_temp_K": np.round(temp_flow_k, 4),
    })


def _load_dataset(kind: str) -> tuple[pd.DataFrame, str]:
    if kind not in VALID_KINDS:
        raise HTTPException(status_code=404, detail=f"Unknown dataset kind: {kind}")

    files = _find_dataset_files(kind)
    if not files:
        return _synthetic_dataset(kind), f"{kind} (synthetic demo)"

    frames = []
    for f in files:
        df = _read_tabular(f)
        if not df.empty:
            frames.append(df)
    if not frames:
        raise HTTPException(status_code=404, detail=f"No readable rows found in {kind}")
    return pd.concat(frames, ignore_index=True), kind


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "aerotwin-backend"}


@app.get("/api/datasets")
def list_datasets():
    out = []
    for kind in VALID_KINDS:
        files = _find_dataset_files(kind)
        out.append({
            "name": kind,
            "file_count": len(files),
            "files": [f.name for f in files],
        })
    return out


@app.get("/api/preview/{kind}")
def preview_dataset(kind: str):
    df, label = _load_dataset(kind)
    head = df.head(20).replace({np.nan: None})
    return {
        "dataset": label,
        "rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "preview": head.to_dict(orient="records"),
    }


@app.get("/api/statistics/{kind}")
def dataset_statistics(kind: str):
    df, _ = _load_dataset(kind)
    stats = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        stats[str(col)] = {
            "count": int(len(s)),
            "mean": float(s.mean()),
            "std": float(s.std()) if len(s) > 1 else 0.0,
            "min": float(s.min()),
            "max": float(s.max()),
        }
    return {"statistics": stats}


@app.post("/api/train/ir-baseline")
def train_ir_baseline():
    df, _ = _load_dataset("IR")
    numeric_df = df.select_dtypes(include=[np.number]).dropna()
    if len(numeric_df) < 20:
        raise HTTPException(status_code=400, detail="Insufficient numeric rows in IR dataset.")

    preferred_features = ["x_over_D", "y_over_D", "blowing_ratio", "x/D", "y/D", "M"]
    feature_cols = [c for c in preferred_features if c in numeric_df.columns]
    if not feature_cols:
        feature_cols = list(numeric_df.columns[:-1])

    target_cols = [c for c in numeric_df.columns if c not in feature_cols]
    if not target_cols:
        raise HTTPException(status_code=400, detail="No target columns found in IR dataset.")

    X = numeric_df[feature_cols].to_numpy()
    Y = numeric_df[target_cols].to_numpy()

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("rf", RandomForestRegressor(
            n_estimators=300,
            max_features=None,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    pipeline.fit(X_train, Y_train if Y_train.shape[1] > 1 else Y_train.ravel())
    Y_pred = pipeline.predict(X_test)
    if Y_pred.ndim == 1:
        Y_pred = Y_pred.reshape(-1, 1)

    metrics = {}
    for idx, col in enumerate(target_cols):
        y_true_col = Y_test[:, idx]
        y_pred_col = Y_pred[:, idx]
        metrics[str(col)] = {
            "MAE": float(mean_absolute_error(y_true_col, y_pred_col)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true_col, y_pred_col))),
            "R2": float(r2_score(y_true_col, y_pred_col)),
        }

    model_path = RESULTS_DIR / "ir_baseline.joblib"
    joblib.dump({"pipeline": pipeline, "features": feature_cols, "targets": target_cols}, model_path)
    with open(RESULTS_DIR / "ir_baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "metrics": metrics,
        "model": "PolynomialFeatures(deg=2) + RandomForestRegressor(n_estimators=300)",
        "saved_to": str(model_path.relative_to(ROOT)).replace("\\", "/"),
    }
