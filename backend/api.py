from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from backend.train_aerotwin import (
    DELTA_T,
    DEVICE,
    MLP,
    T_REF,
    YOUNGS_MODULUS,
    stress_components,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIRS = [ROOT / "data" / "raw", ROOT / "backend" / "data" / "raw"]
RESULTS_DIR = ROOT / "backend" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

VALID_KINDS = ("IR", "PIV", "Anemometry")
SUPPORTED_EXTS = {".csv", ".tsv", ".txt", ".dat", ".json", ".parquet", ".xlsx"}

app = FastAPI(title="AeroTwin Research & Deployment API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/api/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")

_MODEL_CACHE: dict[str, object] = {}


class FieldRequest(BaseModel):
    z: float = Field(0.5, ge=0.0, le=1.0)
    t: float = Field(1.0, ge=0.0, le=1.0)
    resolution: int = Field(28, ge=12, le=48)


class VolumeRequest(BaseModel):
    t: float = Field(1.0, ge=0.0, le=1.0)
    resolution: int = Field(10, ge=6, le=14)


class PrecursorRequest(BaseModel):
    x_over_D: float = Field(5.0, ge=0.0, le=25.0)
    y_over_D: float = Field(0.0, ge=-3.0, le=3.0)
    blowing_ratio: float = Field(1.0, ge=0.2, le=3.0)
    mainstream_temp_K: float = Field(1150.0, ge=300.0, le=2000.0)
    coolant_temp_K: float = Field(620.0, ge=250.0, le=1200.0)
    current_temp_K: float = Field(920.0, ge=250.0, le=2000.0)
    heating_rate_K_per_s: float = Field(4.5, ge=-50.0, le=100.0)
    horizon_s: int = Field(60, ge=10, le=300)
    warning_threshold_K: float = Field(1020.0, ge=300.0, le=2200.0)
    critical_threshold_K: float = Field(1100.0, ge=300.0, le=2400.0)


def _get_pinn_models():
    thermal_path = RESULTS_DIR / "thermal_pinn.pth"
    mech_path = RESULTS_DIR / "thermoelastic_pinn.pth"
    if not thermal_path.exists() or not mech_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Trained PINN checkpoints not found. Run backend/train_aerotwin.py first.",
        )

    if "thermal" not in _MODEL_CACHE:
        thermal = MLP(4, 1, width=64, depth=4).to(DEVICE)
        thermal.load_state_dict(torch.load(thermal_path, map_location=DEVICE, weights_only=True))
        thermal.eval()
        _MODEL_CACHE["thermal"] = thermal

    if "mechanical" not in _MODEL_CACHE:
        mech = MLP(4, 3, width=64, depth=4).to(DEVICE)
        mech.load_state_dict(torch.load(mech_path, map_location=DEVICE, weights_only=True))
        mech.eval()
        _MODEL_CACHE["mechanical"] = mech

    return _MODEL_CACHE["thermal"], _MODEL_CACHE["mechanical"]


def _get_ir_surrogate():
    ir_path = RESULTS_DIR / "ir_baseline.joblib"
    if not ir_path.exists():
        train_ir_baseline()
    if "ir_bundle" not in _MODEL_CACHE:
        _MODEL_CACHE["ir_bundle"] = joblib.load(ir_path)
    return _MODEL_CACHE["ir_bundle"]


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
        holes = (
            np.exp(-((y_d + 1.5) ** 2) / 0.45)
            + np.exp(-(y_d ** 2) / 0.45)
            + np.exp(-((y_d - 1.5) ** 2) / 0.45)
        )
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
    return {
        "status": "ok",
        "service": "aerotwin-backend",
        "pinn_ready": (RESULTS_DIR / "thermal_pinn.pth").exists()
        and (RESULTS_DIR / "thermoelastic_pinn.pth").exists(),
    }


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
    bundle = {"pipeline": pipeline, "features": feature_cols, "targets": target_cols}
    joblib.dump(bundle, model_path)
    _MODEL_CACHE["ir_bundle"] = bundle

    with open(RESULTS_DIR / "ir_baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "metrics": metrics,
        "model": "PolynomialFeatures(deg=2) + RandomForestRegressor(n_estimators=300)",
        "saved_to": str(model_path.relative_to(ROOT)).replace("\\", "/"),
    }


@app.get("/api/pinn/status")
def pinn_status():
    metrics_path = RESULTS_DIR / "metrics.json"
    ir_metrics_path = RESULTS_DIR / "ir_baseline_metrics.json"
    pinn_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
    ir_metrics = json.loads(ir_metrics_path.read_text(encoding="utf-8")) if ir_metrics_path.exists() else None
    return {
        "thermal_model_loaded": (RESULTS_DIR / "thermal_pinn.pth").exists(),
        "mechanical_model_loaded": (RESULTS_DIR / "thermoelastic_pinn.pth").exists(),
        "ir_surrogate_loaded": (RESULTS_DIR / "ir_baseline.joblib").exists(),
        "pinn_metrics": pinn_metrics,
        "ir_metrics": ir_metrics,
    }


@app.post("/api/pinn/field")
def evaluate_pinn_field(req: FieldRequest):
    thermal_model, mech_model = _get_pinn_models()
    res = req.resolution

    x = torch.linspace(0.0, 1.0, res, device=DEVICE)
    y = torch.linspace(0.0, 1.0, res, device=DEVICE)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    Z = torch.full_like(X, float(req.z))
    TT = torch.full_like(X, float(req.t))
    coords = torch.stack(
        [X.reshape(-1), Y.reshape(-1), Z.reshape(-1), TT.reshape(-1)], dim=1
    )

    with torch.no_grad():
        theta_pred = thermal_model(coords)
        temp_k = (T_REF + DELTA_T * theta_pred).cpu().numpy().reshape(res, res)

    _, _, s = stress_components(thermal_model, mech_model, coords)
    sxx, syy, szz, sxy, sxz, syz = [v.detach() for v in s]
    von_mises = torch.sqrt(
        torch.clamp(
            0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
            + 3.0 * (sxy ** 2 + sxz ** 2 + syz ** 2),
            min=0.0,
        )
    )
    vm_mpa = (von_mises.cpu().numpy().reshape(res, res) * YOUNGS_MODULUS / 1e6)

    return {
        "z": req.z,
        "t": req.t,
        "resolution": res,
        "temperature_K": np.round(temp_k, 3).tolist(),
        "von_mises_stress_MPa": np.round(vm_mpa, 3).tolist(),
        "summary": {
            "min_temp_K": float(np.min(temp_k)),
            "max_temp_K": float(np.max(temp_k)),
            "mean_temp_K": float(np.mean(temp_k)),
            "min_stress_MPa": float(np.min(vm_mpa)),
            "max_stress_MPa": float(np.max(vm_mpa)),
            "mean_stress_MPa": float(np.mean(vm_mpa)),
        },
    }


@app.post("/api/pinn/volume")
def evaluate_pinn_volume(req: VolumeRequest):
    thermal_model, mech_model = _get_pinn_models()
    res = req.resolution

    lin = torch.linspace(0.0, 1.0, res, device=DEVICE)
    X, Y, Z = torch.meshgrid(lin, lin, lin, indexing="ij")
    TT = torch.full_like(X, float(req.t))
    coords = torch.stack(
        [X.reshape(-1), Y.reshape(-1), Z.reshape(-1), TT.reshape(-1)], dim=1
    )

    with torch.no_grad():
        theta_pred = thermal_model(coords)
        temp_k = (T_REF + DELTA_T * theta_pred).cpu().numpy().reshape(-1)

    _, _, s = stress_components(thermal_model, mech_model, coords)
    sxx, syy, szz, sxy, sxz, syz = [v.detach() for v in s]
    von_mises = torch.sqrt(
        torch.clamp(
            0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
            + 3.0 * (sxy ** 2 + sxz ** 2 + syz ** 2),
            min=0.0,
        )
    )
    vm_mpa = (von_mises.cpu().numpy().reshape(-1) * YOUNGS_MODULUS / 1e6)

    cx = X.reshape(-1).cpu().numpy()
    cy = Y.reshape(-1).cpu().numpy()
    cz = Z.reshape(-1).cpu().numpy()

    points = [
        {
            "x": round(float(cx[i]), 3),
            "y": round(float(cy[i]), 3),
            "z": round(float(cz[i]), 3),
            "temp_K": round(float(temp_k[i]), 2),
            "stress_MPa": round(float(vm_mpa[i]), 2),
        }
        for i in range(len(cx))
    ]

    return {
        "t": req.t,
        "resolution": res,
        "points": points,
        "summary": {
            "min_temp_K": float(np.min(temp_k)),
            "max_temp_K": float(np.max(temp_k)),
            "min_stress_MPa": float(np.min(vm_mpa)),
            "max_stress_MPa": float(np.max(vm_mpa)),
        },
    }


@app.post("/api/predict/precursor")
def predict_precursor(req: PrecursorRequest):
    """
    Proactive early-warning predictor:
    Combines the trained IR film-cooling surrogate (effectiveness eta) with
    a transient thermal-relaxation + ramp model and thermoelastic stress coupling
    to forecast temperature and von Mises stress BEFORE threshold breach.
    """
    ir_bundle = _get_ir_surrogate()
    pipeline = ir_bundle["pipeline"]
    features = ir_bundle["features"]
    targets = ir_bundle["targets"]

    row = np.array([[
        req.x_over_D if f in ("x_over_D", "x/D") else
        req.y_over_D if f in ("y_over_D", "y/D") else
        req.blowing_ratio
        for f in features
    ]], dtype=float)
    pred = pipeline.predict(row)
    if pred.ndim == 1:
        pred = pred.reshape(1, -1)

    if "effectiveness_eta" in targets:
        eta = float(np.clip(pred[0, targets.index("effectiveness_eta")], 0.01, 0.95))
    else:
        eta = float(np.clip(0.55 * np.exp(-0.06 * req.x_over_D / max(req.blowing_ratio, 0.2)), 0.01, 0.95))

    # Adiabatic wall equilibrium temperature under film cooling + thermal ramp driver
    t_adiabatic = req.mainstream_temp_K - eta * (req.mainstream_temp_K - req.coolant_temp_K)
    tau_s = 28.0  # thermal inertia time constant (seconds)

    # Also query PINN stress-to-temperature sensitivity at cube center for thermoelastic coupling
    thermal_model, mech_model = _get_pinn_models()
    probe = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32, device=DEVICE)
    _, _, s = stress_components(thermal_model, mech_model, probe)
    sxx, syy, szz, sxy, sxz, syz = [v.detach() for v in s]
    vm_ref_mpa = float(
        torch.sqrt(
            torch.clamp(
                0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                + 3.0 * (sxy ** 2 + sxz ** 2 + syz ** 2),
                min=0.0,
            )
        ).cpu().item() * YOUNGS_MODULUS / 1e6
    )
    stress_per_kelvin = max(vm_ref_mpa / DELTA_T, 0.85)

    steps = np.linspace(0.0, float(req.horizon_s), 25)
    trajectory = []
    time_to_warning = None
    time_to_critical = None

    for dt in steps:
        # Transient approach toward driven equilibrium + external heating ramp
        driven_eq = t_adiabatic + req.heating_rate_K_per_s * dt * (1.0 - 0.55 * eta)
        temp_pred = driven_eq + (req.current_temp_K - t_adiabatic) * np.exp(-dt / tau_s)
        delta_t_blade = max(temp_pred - req.coolant_temp_K, 0.0)
        stress_pred_mpa = delta_t_blade * stress_per_kelvin * 0.45

        if time_to_warning is None and temp_pred >= req.warning_threshold_K:
            time_to_warning = float(dt)
        if time_to_critical is None and temp_pred >= req.critical_threshold_K:
            time_to_critical = float(dt)

        trajectory.append({
            "time_s": round(float(dt), 1),
            "predicted_temp_K": round(float(temp_pred), 2),
            "predicted_stress_MPa": round(float(stress_pred_mpa), 2),
            "warning_threshold_K": req.warning_threshold_K,
            "critical_threshold_K": req.critical_threshold_K,
        })

    peak_temp = max(p["predicted_temp_K"] for p in trajectory)
    peak_stress = max(p["predicted_stress_MPa"] for p in trajectory)

    if time_to_critical is not None:
        risk_level = "CRITICAL"
        recommendation = (
            f"Critical thermal limit ({req.critical_threshold_K:.0f} K) predicted in "
            f"{time_to_critical:.1f} s. Increase blowing ratio above {min(req.blowing_ratio + 0.5, 2.5):.1f} "
            f"and lower coolant temperature immediately."
        )
    elif time_to_warning is not None:
        risk_level = "WARNING"
        recommendation = (
            f"Warning threshold ({req.warning_threshold_K:.0f} K) predicted in "
            f"{time_to_warning:.1f} s. Pre-emptively increase film-cooling blowing ratio by +0.3."
        )
    elif peak_temp > req.current_temp_K + 25.0:
        risk_level = "ELEVATED"
        recommendation = "Positive thermal ramp detected, but peak stays below warning threshold within horizon."
    else:
        risk_level = "NOMINAL"
        recommendation = "Predicted blade temperature and thermal stress remain within safe operating envelope."

    return {
        "film_cooling_effectiveness": round(eta, 4),
        "adiabatic_equilibrium_K": round(float(t_adiabatic), 2),
        "peak_predicted_temp_K": round(peak_temp, 2),
        "peak_predicted_stress_MPa": round(peak_stress, 2),
        "time_to_warning_s": time_to_warning,
        "time_to_critical_s": time_to_critical,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "trajectory": trajectory,
    }
