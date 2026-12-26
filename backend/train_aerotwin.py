
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ----------------------------- Configuration -----------------------------

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "backend" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# Thermal problem: normalized cube [0,1]^3 and time [0,1]
ALPHA = 0.01                  # dimensionless thermal diffusivity for demo
T_REF = 300.0                 # K
DELTA_T = 100.0               # K; physical temperature = T_REF + DELTA_T * theta
N_SENSORS = 600
N_THERMAL_COLLOCATION = 800
N_THERMAL_BOUNDARY = 300
N_THERMAL_INITIAL = 300
THERMAL_EPOCHS = 1200

# Mechanical problem: isotropic, linear, small-strain thermoelasticity
YOUNGS_MODULUS = 200e9        # Pa (illustrative material value; replace for blade alloy)
POISSON_RATIO = 0.30
THERMAL_EXPANSION = 12e-6     # 1/K (illustrative; replace for blade alloy)
N_MECH_COLLOCATION = 300
N_MECH_BOUNDARY = 150
MECHANICAL_EPOCHS = 500

torch.manual_seed(SEED)
np.random.seed(SEED)

# ----------------------------- Neural networks ----------------------------

class MLP(nn.Module):
    def __init__(self, in_features, out_features, width=64, depth=4):
        super().__init__()
        layers = [nn.Linear(in_features, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, out_features)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ----------------------------- Synthetic data -----------------------------

def exact_theta(coords):
    """Analytical solution of theta_t = alpha * Laplacian(theta)."""
    x, y, z, t = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3], coords[:, 3:4]
    return (
        torch.exp(-3.0 * ALPHA * np.pi**2 * t)
        * torch.sin(np.pi * x)
        * torch.sin(np.pi * y)
        * torch.sin(np.pi * z)
    )


def make_synthetic_sensor_data(n):
    """Synthetic sensor samples; replace with parsed IR measurements later."""
    coords = torch.rand(n, 4, device=DEVICE)
    theta = exact_theta(coords)
    # Small measurement noise to mimic imperfect observations.
    theta = theta + 0.002 * torch.randn_like(theta)
    return coords, theta


def sample_interior(n, requires_grad=False):
    pts = torch.rand(n, 4, device=DEVICE)
    pts.requires_grad_(requires_grad)
    return pts


def sample_thermal_boundary(n):
    """Sample all six faces of the cube; theta=0 on all faces."""
    pts = torch.rand(n, 4, device=DEVICE)
    face = torch.randint(0, 6, (n,), device=DEVICE)
    for i in range(n):
        f = int(face[i].item())
        axis, value = f // 2, float(f % 2)
        pts[i, axis] = value
    return pts


def sample_initial(n):
    pts = torch.rand(n, 4, device=DEVICE)
    pts[:, 3] = 0.0
    return pts


# ----------------------------- Thermal PINN -------------------------------

def thermal_residual(model, coords):
    coords = coords.detach().clone().requires_grad_(True)
    theta = model(coords)
    grad = torch.autograd.grad(
        theta.sum(), coords, create_graph=True
    )[0]
    theta_x, theta_y, theta_z, theta_t = [grad[:, i:i+1] for i in range(4)]

    theta_xx = torch.autograd.grad(
        theta_x.sum(), coords, create_graph=True
    )[0][:, 0:1]
    theta_yy = torch.autograd.grad(
        theta_y.sum(), coords, create_graph=True
    )[0][:, 1:2]
    theta_zz = torch.autograd.grad(
        theta_z.sum(), coords, create_graph=True
    )[0][:, 2:3]

    return theta_t - ALPHA * (theta_xx + theta_yy + theta_zz)


def train_thermal_pinn():
    print("\n=== Training thermal PINN ===")
    model = MLP(4, 1, width=64, depth=4).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=THERMAL_EPOCHS, eta_min=1e-5
    )

    sensor_x, sensor_theta = make_synthetic_sensor_data(N_SENSORS)
    collocation = sample_interior(N_THERMAL_COLLOCATION)
    boundary = sample_thermal_boundary(N_THERMAL_BOUNDARY)
    initial = sample_initial(N_THERMAL_INITIAL)
    initial_theta = exact_theta(initial)

    history = []

    def compute_thermal_loss():
        pred_sensor = model(sensor_x)
        loss_data = torch.mean((pred_sensor - sensor_theta) ** 2)

        residual = thermal_residual(model, collocation)
        loss_physics = torch.mean(residual ** 2)

        loss_boundary = torch.mean(model(boundary) ** 2)
        loss_initial = torch.mean((model(initial) - initial_theta) ** 2)

        # Higher physics/BC/IC weights help denoise noisy sensor samples.
        loss = (
            10.0 * loss_data
            + 20.0 * loss_physics
            + 25.0 * loss_boundary
            + 25.0 * loss_initial
        )
        return loss, loss_data, loss_physics

    for epoch in range(1, THERMAL_EPOCHS + 1):
        optimizer.zero_grad()
        loss, loss_data, loss_physics = compute_thermal_loss()
        loss.backward()
        optimizer.step()
        scheduler.step()
        history.append(float(loss.detach().cpu()))

        if epoch == 1 or epoch % 200 == 0:
            print(
                f"Thermal epoch {epoch:4d}/{THERMAL_EPOCHS} | "
                f"total={loss.item():.6e} | data={loss_data.item():.3e} | "
                f"PDE={loss_physics.item():.3e}"
            )

    torch.save(model.state_dict(), RESULTS / "thermal_pinn.pth")
    np.savetxt(RESULTS / "thermal_training_loss.csv",
               np.asarray(history), delimiter=",", header="loss", comments="")
    plot_loss(history, "Thermal PINN training loss",
              RESULTS / "thermal_training_loss.png")
    return model


# ----------------------------- Thermoelastic PINN -------------------------

def displacement_strain(model, coords):
    """
    Return displacement and small-strain components.
    Coordinates are (x,y,z,t); displacement is (u,v,w).
    """
    coords = coords.detach().clone().requires_grad_(True)
    disp = model(coords)
    grads = []
    for j in range(3):
        g = torch.autograd.grad(
            disp[:, j:j+1].sum(), coords, create_graph=True,
            retain_graph=True
        )[0]
        grads.append(g[:, 0:3])

    ux, uy, uz = grads
    exx = ux[:, 0:1]
    eyy = uy[:, 1:2]
    ezz = uz[:, 2:3]
    exy = 0.5 * (ux[:, 1:2] + uy[:, 0:1])
    exz = 0.5 * (ux[:, 2:3] + uz[:, 0:1])
    eyz = 0.5 * (uy[:, 2:3] + uz[:, 1:2])
    return coords, disp, (exx, eyy, ezz, exy, exz, eyz)


def stress_components(thermal_model, mech_model, coords):
    """
    Dimensionless stress sigma/E for isotropic linear thermoelasticity:
    sigma = 2*mu*(epsilon - epsilon_th) + lambda*tr(epsilon-epsilon_th)*I.
    """
    coords, disp, strain = displacement_strain(mech_model, coords)
    exx, eyy, ezz, exy, exz, eyz = strain

    theta = thermal_model(coords)
    temp_kelvin = T_REF + DELTA_T * theta
    thermal_strain = THERMAL_EXPANSION * (temp_kelvin - T_REF)

    # Divide Lamé constants by E, so stress is normalized by Young's modulus.
    nu = POISSON_RATIO
    mu_bar = 1.0 / (2.0 * (1.0 + nu))
    lam_bar = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    e_th = thermal_strain
    mxx = exx - e_th
    myy = eyy - e_th
    mzz = ezz - e_th
    trace = mxx + myy + mzz

    sxx = 2 * mu_bar * mxx + lam_bar * trace
    syy = 2 * mu_bar * myy + lam_bar * trace
    szz = 2 * mu_bar * mzz + lam_bar * trace
    sxy = 2 * mu_bar * exy
    sxz = 2 * mu_bar * exz
    syz = 2 * mu_bar * eyz

    return coords, disp, (sxx, syy, szz, sxy, sxz, syz)


def mechanical_equilibrium_residual(thermal_model, mech_model, coords):
    coords, _, s = stress_components(thermal_model, mech_model, coords)
    sxx, syy, szz, sxy, sxz, syz = s

    def derivative(value, axis):
        return torch.autograd.grad(
            value.sum(), coords, create_graph=True, retain_graph=True
        )[0][:, axis:axis+1]

    # div(sigma) = 0 in the absence of body forces.
    rx = derivative(sxx, 0) + derivative(sxy, 1) + derivative(sxz, 2)
    ry = derivative(sxy, 0) + derivative(syy, 1) + derivative(syz, 2)
    rz = derivative(sxz, 0) + derivative(syz, 1) + derivative(szz, 2)
    return rx, ry, rz


def sample_mechanical_boundaries(n):
    """
    Return boundary points, face normals, and face IDs.
    x=0 is clamped; all other faces are traction-free.
    """
    pts = torch.rand(n, 4, device=DEVICE)
    normals = torch.zeros(n, 3, device=DEVICE)
    face_ids = torch.randint(0, 6, (n,), device=DEVICE)

    for i in range(n):
        f = int(face_ids[i].item())
        axis, side = f // 2, f % 2
        pts[i, axis] = float(side)
        normals[i, axis] = -1.0 if side == 0 else 1.0

    return pts, normals, face_ids


def train_mechanical_pinn(thermal_model):
    print("\n=== Training thermoelastic PINN ===")
    # Freeze thermal network weights, but retain coordinate gradients through it.
    thermal_model.eval()
    for p in thermal_model.parameters():
        p.requires_grad_(False)

    mech_model = MLP(4, 3).to(DEVICE)
    optimizer = torch.optim.Adam(mech_model.parameters(), lr=5e-4)

    interior = sample_interior(N_MECH_COLLOCATION)
    boundary, normals, face_ids = sample_mechanical_boundaries(N_MECH_BOUNDARY)
    clamp_mask = face_ids == 0  # x=0 face
    free_mask = ~clamp_mask

    history = []

    for epoch in range(1, MECHANICAL_EPOCHS + 1):
        optimizer.zero_grad()

        rx, ry, rz = mechanical_equilibrium_residual(
            thermal_model, mech_model, interior
        )
        loss_equilibrium = (
            torch.mean(rx**2) + torch.mean(ry**2) + torch.mean(rz**2)
        )

        # Displacement is zero on the clamped x=0 face.
        if torch.any(clamp_mask):
            clamp_disp = mech_model(boundary[clamp_mask])
            loss_clamp = torch.mean(clamp_disp**2)
        else:
            loss_clamp = torch.zeros((), device=DEVICE)

        # Traction-free boundary: sigma . n = 0 on remaining faces.
        if torch.any(free_mask):
            bcoords, _, s = stress_components(
                thermal_model, mech_model, boundary[free_mask]
            )
            del bcoords
            sxx, syy, szz, sxy, sxz, syz = s
            n = normals[free_mask]
            tx = sxx*n[:, 0:1] + sxy*n[:, 1:2] + sxz*n[:, 2:3]
            ty = sxy*n[:, 0:1] + syy*n[:, 1:2] + syz*n[:, 2:3]
            tz = sxz*n[:, 0:1] + syz*n[:, 1:2] + szz*n[:, 2:3]
            loss_traction = torch.mean(tx**2 + ty**2 + tz**2)
        else:
            loss_traction = torch.zeros((), device=DEVICE)

        loss = loss_equilibrium + 20.0 * loss_clamp + 5.0 * loss_traction
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu()))

        if epoch == 1 or epoch % 100 == 0:
            print(
                f"Mechanical epoch {epoch:4d}/{MECHANICAL_EPOCHS} | "
                f"total={loss.item():.6e} | equilibrium={loss_equilibrium.item():.3e} | "
                f"traction={loss_traction.item():.3e}"
            )

    torch.save(mech_model.state_dict(), RESULTS / "thermoelastic_pinn.pth")
    np.savetxt(RESULTS / "mechanical_training_loss.csv",
               np.asarray(history), delimiter=",", header="loss", comments="")
    plot_loss(history, "Thermoelastic PINN training loss",
              RESULTS / "mechanical_training_loss.png")
    return mech_model


# ----------------------------- Evaluation and plots -----------------------

def plot_loss(history, title, path):
    plt.figure(figsize=(7, 4))
    plt.plot(history)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def make_slice_grid(resolution=60, z_value=0.5, time_value=1.0):
    x = torch.linspace(0, 1, resolution, device=DEVICE)
    y = torch.linspace(0, 1, resolution, device=DEVICE)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    Z = torch.full_like(X, z_value)
    TT = torch.full_like(X, time_value)
    coords = torch.stack(
        [X.reshape(-1), Y.reshape(-1), Z.reshape(-1), TT.reshape(-1)], dim=1
    )
    return X.cpu().numpy(), Y.cpu().numpy(), coords


def evaluate_and_plot(thermal_model, mech_model):
    thermal_model.eval()
    mech_model.eval()
    X, Y, coords = make_slice_grid()

    with torch.no_grad():
        theta_pred = thermal_model(coords)
        temp = (T_REF + DELTA_T * theta_pred).cpu().numpy().reshape(X.shape)

    # Temperature validation against the known synthetic analytical solution.
    with torch.no_grad():
        theta_true = exact_theta(coords)
        temp_true = (T_REF + DELTA_T * theta_true).cpu().numpy()
    mae = float(np.mean(np.abs((T_REF + DELTA_T * theta_pred).cpu().numpy() - temp_true)))
    rmse = float(np.sqrt(np.mean(((T_REF + DELTA_T * theta_pred).cpu().numpy() - temp_true)**2)))

    plt.figure(figsize=(7, 5))
    plt.imshow(temp.T, origin="lower", extent=[0, 1, 0, 1],
               cmap="inferno", aspect="equal")
    plt.colorbar(label="Temperature (K)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("AeroTwin predicted temperature slice (z=0.5, t=1)")
    plt.tight_layout()
    plt.savefig(RESULTS / "temperature_slice.png", dpi=180)
    plt.close()

    # Stress evaluation requires derivatives, so do not wrap in no_grad().
    _, _, s = stress_components(thermal_model, mech_model, coords)
    sxx, syy, szz, sxy, sxz, syz = [v.detach() for v in s]
    von_mises = torch.sqrt(torch.clamp(
        0.5 * ((sxx-syy)**2 + (syy-szz)**2 + (szz-sxx)**2)
        + 3.0 * (sxy**2 + sxz**2 + syz**2), min=0.0
    ))
    # Stress components are normalized by E; convert to MPa.
    vm_mpa = (von_mises.cpu().numpy().reshape(X.shape) * YOUNGS_MODULUS / 1e6)

    plt.figure(figsize=(7, 5))
    plt.imshow(vm_mpa.T, origin="lower", extent=[0, 1, 0, 1],
               cmap="viridis", aspect="equal")
    plt.colorbar(label="Von Mises stress (MPa, model estimate)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("AeroTwin estimated thermal stress slice (z=0.5, t=1)")
    plt.tight_layout()
    plt.savefig(RESULTS / "von_mises_stress_slice.png", dpi=180)
    plt.close()

    metrics = {
        "synthetic_test_temperature_MAE_K": mae,
        "synthetic_test_temperature_RMSE_K": rmse,
        "note": "Metrics compare against the synthetic analytical solution, not experimental turbine data."
    }
    with open(RESULTS / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Evaluation ===")
    print(f"Synthetic analytical temperature MAE:  {mae:.6f} K")
    print(f"Synthetic analytical temperature RMSE: {rmse:.6f} K")
    print("Saved plots, checkpoints and metrics to:", RESULTS)


def main():
    print("AeroTwin running on:", DEVICE)
    print("This run uses synthetic demonstration data.")
    thermal_model = train_thermal_pinn()
    mechanical_model = train_mechanical_pinn(thermal_model)
    evaluate_and_plot(thermal_model, mechanical_model)
    print("\nAeroTwin prototype run completed.")


if __name__ == "__main__":
    main()
