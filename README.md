
## Scope

This Week 1–2 baseline demonstrates a sequential workflow:

1. A 3D transient heat-conduction PINN predicts temperature.
2. A thermoelastic PINN predicts displacement and derives stress from the predicted temperature field.
3. Temperature and von Mises stress are plotted on a 2D slice through a normalized 3D cube.

**Current limitation:** this is not yet a turbine-CAD simulation. It uses synthetic analytical temperature observations and a simplified unit-cube domain. Material constants are illustrative and must be replaced with verified turbine-alloy properties.

## Setup (Windows PowerShell)

From the AeroTwin project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
python backend/train_aerotwin.py
```

If PowerShell blocks activation, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Running the Backend API & Frontend Dashboard

Start the FastAPI server from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the React/Vite dashboard:

```powershell
cd frontend
npm install
npm run dev
```

Available API endpoints in `backend/api.py`:

- `GET /api/health` — backend health check
- `GET /api/datasets` — lists available `IR`, `PIV`, and `Anemometry` files in `data/raw/{kind}` or `backend/data/raw/{kind}`
- `GET /api/preview/{kind}` — returns row/column preview (with synthetic demo fallback if no raw files are present)
- `GET /api/statistics/{kind}` — returns numeric summary statistics
- `POST /api/train/ir-baseline` — trains a `PolynomialFeatures(deg=2) + RandomForestRegressor` surrogate and saves `backend/results/ir_baseline.joblib`

## Outputs

Generated in `backend/results/`:

- `thermal_pinn.pth`
- `thermoelastic_pinn.pth`
- `thermal_training_loss.png`
- `mechanical_training_loss.png`
- `temperature_slice.png`
- `von_mises_stress_slice.png`
- `metrics.json`

The reported temperature MAE/RMSE are measured against the synthetic analytical solution only. They are not experimental accuracy claims.

## Physics included

Thermal equation:

`theta_t = alpha * (theta_xx + theta_yy + theta_zz)`

Thermoelastic equilibrium (no body force):

`div(sigma) = 0`

Small-strain isotropic thermoelastic constitutive model:

`sigma = 2*mu*(epsilon - epsilon_thermal) + lambda*trace(epsilon - epsilon_thermal)*I`

The mechanical prototype clamps the x=0 face and applies traction-free conditions on the other cube faces.

## Replacing synthetic data later

Do not simply concatenate IR, PIV and anemometry files. First inspect each archive and identify:

- coordinate system and units
- measurement location (surface or volume)
- temperature / velocity / pressure fields
- time and operating conditions
- geometry and coordinate registration
- uncertainty and missing values

IR data can supervise surface temperature. PIV and anemometry provide flow-velocity information; they do not directly provide temperature labels. The real-data loader and loss terms should be added after inspecting the actual files.

## Important engineering limitations

- The cube is not a turbine blade mesh.
- The heat equation is conduction-only; it does not yet solve conjugate heat transfer or Navier–Stokes.
- The mechanical model is small-strain, isotropic, linear thermoelasticity.
- Stress results depend strongly on material constants and mechanical boundary conditions.
- Validate against independent experimental measurements and/or a trusted FEM/CFD reference before making engineering claims.
