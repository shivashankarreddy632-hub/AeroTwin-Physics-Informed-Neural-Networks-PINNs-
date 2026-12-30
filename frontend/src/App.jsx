import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Database,
  Flame,
  Wind,
  RefreshCw,
  PlayCircle,
  AlertTriangle,
  CheckCircle2,
  Thermometer,
  Gauge,
  ShieldAlert,
  Sliders,
} from 'lucide-react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  BarChart,
  Bar,
  ReferenceLine,
  Legend,
} from 'recharts';

const API = 'http://127.0.0.1:8000';

function colorInferno(t) {
  const c = Math.max(0, Math.min(1, t));
  const r = Math.round(255 * Math.min(1, 1.5 * c + 0.1));
  const g = Math.round(255 * Math.pow(c, 1.6));
  const b = Math.round(255 * (0.35 * Math.sin(Math.PI * c) + 0.15 * (1 - c)));
  return [r, g, b];
}

function colorViridis(t) {
  const c = Math.max(0, Math.min(1, t));
  const r = Math.round(68 + c * (253 - 68));
  const g = Math.round(1 + c * (231 - 1));
  const b = Math.round(84 + Math.sin(Math.PI * c) * 100 - c * 47);
  return [r, Math.max(0, Math.min(255, g)), Math.max(0, Math.min(255, b))];
}

function HeatmapCanvas({ grid, title, unit, colorFn }) {
  const canvasRef = useRef(null);
  const [hoverInfo, setHoverInfo] = useState(null);
  const flat = grid ? grid.flat() : [];
  const minVal = flat.length ? Math.min(...flat) : 0;
  const maxVal = flat.length ? Math.max(...flat) : 1;
  const midVal = (minVal + maxVal) / 2;

  useEffect(() => {
    if (!grid || !grid.length || !canvasRef.current) return;
    const rows = grid.length;
    const cols = grid[0].length;
    const canvas = canvasRef.current;
    canvas.width = cols;
    canvas.height = rows;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(cols, rows);
    const span = maxVal - minVal || 1e-6;

    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const val = grid[rows - 1 - i][j];
        const norm = (val - minVal) / span;
        const [r, g, b] = colorFn(norm);
        const idx = (i * cols + j) * 4;
        img.data[idx] = r;
        img.data[idx + 1] = g;
        img.data[idx + 2] = b;
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [grid, minVal, maxVal, colorFn]);

  function handleMove(e) {
    if (!grid || !grid.length || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const u = Math.max(0, Math.min(0.999, (e.clientX - rect.left) / rect.width));
    const v = Math.max(0, Math.min(0.999, 1 - (e.clientY - rect.top) / rect.height));
    const rows = grid.length;
    const cols = grid[0].length;
    const r = Math.floor(v * rows);
    const c = Math.floor(u * cols);
    setHoverInfo({
      x: u.toFixed(2),
      y: v.toFixed(2),
      val: grid[r][c].toFixed(2),
    });
  }

  const gradStops = [0, 0.25, 0.5, 0.75, 1]
    .map((p) => {
      const [r, g, b] = colorFn(p);
      return `rgb(${r},${g},${b}) ${Math.round(p * 100)}%`;
    })
    .join(', ');

  return (
    <div className="heatmap-card">
      <div className="heatmap-head">
        <b>{title}</b>
        <span>
          {hoverInfo
            ? `(x=${hoverInfo.x}, y=${hoverInfo.y}) = ${hoverInfo.val} ${unit}`
            : `${minVal.toFixed(1)} – ${maxVal.toFixed(1)} ${unit}`}
        </span>
      </div>
      <canvas
        ref={canvasRef}
        className="heatmap-canvas"
        onMouseMove={handleMove}
        onMouseLeave={() => setHoverInfo(null)}
      />
      <div className="colorbar" style={{ background: `linear-gradient(90deg, ${gradStops})` }} />
      <div className="heatmap-axis">
        <span>{minVal.toFixed(1)} {unit}</span>
        <span>{midVal.toFixed(1)} {unit}</span>
        <span>{maxVal.toFixed(1)} {unit}</span>
      </div>
    </div>
  );
}

function Turbine3DCanvas({ points, mode }) {
  const canvasRef = useRef(null);
  const projectedRef = useRef([]);
  const [angles, setAngles] = useState({ yaw: 0.65, pitch: 0.42 });
  const [hoverPt, setHoverPt] = useState(null);
  const dragRef = useRef(null);

  const isTemp = mode === 'temp';
  const colorFn = isTemp ? colorInferno : colorViridis;
  const values = points ? points.map((p) => (isTemp ? p.temp_K : p.stress_MPa)) : [];
  const minVal = values.length ? Math.min(...values) : 0;
  const maxVal = values.length ? Math.max(...values) : 1;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !points || !points.length) return;
    const w = (canvas.width = 640);
    const h = (canvas.height = 380);
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#09121d';
    ctx.fillRect(0, 0, w, h);

    const cy = Math.cos(angles.yaw);
    const sy = Math.sin(angles.yaw);
    const cp = Math.cos(angles.pitch);
    const sp = Math.sin(angles.pitch);
    const span = maxVal - minVal || 1e-6;

    // Map [0,1]^3 PINN domain onto a twisted 3D turbine blade envelope
    const projected = points.map((p) => {
      const chord = p.x - 0.5;
      const camber = 0.14 * Math.sin(Math.PI * p.x);
      const thick = (p.y - 0.5) * 0.28 * Math.sin(Math.PI * Math.max(0.05, Math.min(0.95, p.x)));
      const spanZ = (p.z - 0.5) * 1.35;
      const twist = p.z * 0.42;

      const bx = chord * Math.cos(twist) - (thick + camber) * Math.sin(twist);
      const by = chord * Math.sin(twist) + (thick + camber) * Math.cos(twist);
      const bz = spanZ;

      // Rotate yaw then pitch
      const x1 = bx * cy - bz * sy;
      const z1 = bx * sy + bz * cy;
      const y2 = by * cp - z1 * sp;
      const z2 = by * sp + z1 * cp;

      const scale = 290 / (3.1 - z2);
      const sx = w / 2 + x1 * scale;
      const syScreen = h / 2 - y2 * scale;
      const val = isTemp ? p.temp_K : p.stress_MPa;
      const norm = (val - minVal) / span;
      const radius = Math.max(2.6, Math.min(7.5, scale * 0.042));
      return { sx, syScreen, z2, norm, radius, raw: p };
    });

    projected.sort((a, b) => a.z2 - b.z2);
    projectedRef.current = projected;

    for (const pt of projected) {
      const [r, g, b] = colorFn(pt.norm);
      ctx.fillStyle = `rgba(${r},${g},${b},${0.45 + 0.55 * pt.norm})`;
      ctx.beginPath();
      ctx.arc(pt.sx, pt.syScreen, pt.radius, 0, Math.PI * 2);
      ctx.fill();

      if (
        hoverPt &&
        pt.raw.x === hoverPt.raw.x &&
        pt.raw.y === hoverPt.raw.y &&
        pt.raw.z === hoverPt.raw.z
      ) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(pt.sx, pt.syScreen, pt.radius + 3, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }, [points, angles, mode, minVal, maxVal, colorFn, isTemp, hoverPt]);

  function handleMouseMove(e) {
    if (dragRef.current) {
      const dx = e.clientX - dragRef.current.x;
      const dy = e.clientY - dragRef.current.y;
      setAngles({
        yaw: dragRef.current.yaw + dx * 0.008,
        pitch: Math.max(-1.3, Math.min(1.3, dragRef.current.pitch + dy * 0.008)),
      });
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas || !projectedRef.current.length) return;
    const rect = canvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const my = ((e.clientY - rect.top) / rect.height) * canvas.height;

    let best = null;
    for (let i = projectedRef.current.length - 1; i >= 0; i--) {
      const pt = projectedRef.current[i];
      const dist = Math.hypot(pt.sx - mx, pt.syScreen - my);
      if (dist <= Math.max(pt.radius + 6, 12)) {
        best = {
          raw: pt.raw,
          px: e.clientX - rect.left,
          py: e.clientY - rect.top,
        };
        break;
      }
    }
    setHoverPt(best);
  }

  return (
    <div className="view3d-wrap">
      <div className="view3d-stage">
        <canvas
          ref={canvasRef}
          className="view3d-canvas"
          onMouseDown={(e) => {
            dragRef.current = { x: e.clientX, y: e.clientY, ...angles };
          }}
          onMouseMove={handleMouseMove}
          onMouseUp={() => {
            dragRef.current = null;
          }}
          onMouseLeave={() => {
            dragRef.current = null;
            setHoverPt(null);
          }}
        />
        {hoverPt && (
          <div
            className="view3d-tooltip"
            style={{
              left: Math.min(hoverPt.px + 14, 520),
              top: Math.max(hoverPt.py - 12, 10),
            }}
          >
            <div>
              <b>Blade Node</b> (x={hoverPt.raw.x.toFixed(2)}, y={hoverPt.raw.y.toFixed(2)}, z=
              {hoverPt.raw.z.toFixed(2)})
            </div>
            <div>Temperature: <b>{hoverPt.raw.temp_K.toFixed(2)} K</b></div>
            <div>Von Mises Stress: <b>{hoverPt.raw.stress_MPa.toFixed(2)} MPa</b></div>
          </div>
        )}
      </div>
      <div className="heatmap-axis">
        <span>
          {hoverPt
            ? `Selected: (x=${hoverPt.raw.x.toFixed(2)}, y=${hoverPt.raw.y.toFixed(2)}, z=${hoverPt.raw.z.toFixed(2)}) · ${hoverPt.raw.temp_K.toFixed(2)} K · ${hoverPt.raw.stress_MPa.toFixed(2)} MPa`
            : 'Hover a point for data · Drag to rotate 3D turbine blade'}
        </span>
        <span>
          Range: {minVal.toFixed(1)} – {maxVal.toFixed(1)} {isTemp ? 'K' : 'MPa'}
        </span>
      </div>
    </div>
  );
}

export default function App() {
  const [section, setSection] = useState('turbine');
  const [health, setHealth] = useState('checking');
  const [pinnStatus, setPinnStatus] = useState(null);
  const [sets, setSets] = useState([]);
  const [kind, setKind] = useState('IR');
  const [preview, setPreview] = useState(null);
  const [stats, setStats] = useState(null);
  const [busy, setBusy] = useState(false);
  const [train, setTrain] = useState(null);
  const [error, setError] = useState('');

  // PINN 3D slice & volume state
  const [sliceZ, setSliceZ] = useState(0.5);
  const [sliceT, setSliceT] = useState(1.0);
  const [fieldData, setFieldData] = useState(null);
  const [volumeData, setVolumeData] = useState(null);
  const [mode3D, setMode3D] = useState('temp');

  // Early-warning precursor state
  const [precursorForm, setPrecursorForm] = useState({
    x_over_D: 5.0,
    y_over_D: 0.0,
    blowing_ratio: 0.85,
    mainstream_temp_K: 1180,
    coolant_temp_K: 620,
    current_temp_K: 930,
    heating_rate_K_per_s: 5.2,
    horizon_s: 60,
    warning_threshold_K: 1020,
    critical_threshold_K: 1100,
  });
  const [precursor, setPrecursor] = useState(null);

  async function refresh() {
    setBusy(true);
    setError('');
    try {
      const h = await fetch(API + '/api/health');
      if (!h.ok) throw Error('Backend is not responding');
      setHealth('online');
      const [d, ps] = await Promise.all([
        fetch(API + '/api/datasets').then((r) => r.json()),
        fetch(API + '/api/pinn/status').then((r) => r.json()),
      ]);
      setSets(d);
      setPinnStatus(ps);
      await Promise.all([
        load(kind),
        evaluateField(sliceZ, sliceT),
        evaluateVolume(sliceT),
        runPrecursor(precursorForm),
      ]);
    } catch (e) {
      setHealth('offline');
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function load(k) {
    setKind(k);
    setError('');
    try {
      const [p, s] = await Promise.all([
        fetch(API + '/api/preview/' + k),
        fetch(API + '/api/statistics/' + k),
      ]);
      const pj = await p.json();
      const sj = await s.json();
      if (!p.ok) throw Error(pj.detail || 'Dataset unavailable');
      if (!s.ok) throw Error(sj.detail || 'Statistics unavailable');
      setPreview(pj);
      setStats(sj);
    } catch (e) {
      setPreview(null);
      setStats(null);
      setError(e.message);
    }
  }

  async function evaluateField(z = sliceZ, t = sliceT) {
    try {
      const r = await fetch(API + '/api/pinn/field', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ z: Number(z), t: Number(t), resolution: 28 }),
      });
      const j = await r.json();
      if (!r.ok) throw Error(j.detail || 'PINN evaluation failed');
      setFieldData(j);
    } catch (e) {
      setError(e.message);
    }
  }

  async function evaluateVolume(t = sliceT) {
    try {
      const r = await fetch(API + '/api/pinn/volume', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ t: Number(t), resolution: 10 }),
      });
      const j = await r.json();
      if (!r.ok) throw Error(j.detail || '3D PINN evaluation failed');
      setVolumeData(j);
    } catch (e) {
      setError(e.message);
    }
  }

  async function runPrecursor(payload = precursorForm) {
    try {
      const r = await fetch(API + '/api/predict/precursor', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const j = await r.json();
      if (!r.ok) throw Error(j.detail || 'Precursor prediction failed');
      setPrecursor(j);
    } catch (e) {
      setError(e.message);
    }
  }

  async function trainIR() {
    setBusy(true);
    setError('');
    try {
      const r = await fetch(API + '/api/train/ir-baseline', { method: 'POST' });
      const j = await r.json();
      if (!r.ok) throw Error(j.detail || 'Training failed');
      setTrain(j);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    refresh();
  }, []);

  const numeric = stats?.statistics || {};
  const chartData = Object.entries(numeric)
    .filter(([, v]) => typeof v.mean === 'number')
    .slice(0, 8)
    .map(([name, v]) => ({
      name: name.length > 17 ? name.slice(0, 17) + '…' : name,
      mean: Number(v.mean.toFixed(4)),
    }));

  const centerlineProfile = React.useMemo(() => {
    if (!fieldData?.temperature_K?.length) return [];
    const midRow = Math.floor(fieldData.temperature_K.length / 2);
    const temps = fieldData.temperature_K[midRow];
    const stresses = fieldData.von_mises_stress_MPa[midRow];
    return temps.map((tVal, idx) => ({
      x: Number((idx / (temps.length - 1)).toFixed(2)),
      temp_K: tVal,
      stress_MPa: stresses[idx],
    }));
  }, [fieldData]);

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brandicon">
            <Activity />
          </div>
          <div>
            <b>AEROTWIN</b>
            <small>TURBINE DIGITAL TWIN</small>
          </div>
        </div>
        <div className="navlabel">MONITORING & AI</div>
        <button
          className={'nav ' + (section === 'turbine' ? 'active' : '')}
          onClick={() => setSection('turbine')}
        >
          <Thermometer size={17} /> Thermal & Stress
        </button>
        <button
          className={'nav ' + (section === 'predictor' ? 'active' : '')}
          onClick={() => setSection('predictor')}
        >
          <ShieldAlert size={17} /> Early-Warning AI
        </button>
        <button
          className={'nav ' + (section === 'data' ? 'active' : '')}
          onClick={() => setSection('data')}
        >
          <Database size={17} /> Data & Surrogate
        </button>
        <div className="navlabel" style={{ marginTop: 18 }}>
          QUICK DATASETS
        </div>
        <button
          className="nav"
          onClick={() => {
            setSection('data');
            load('IR');
          }}
        >
          <Flame size={17} /> Thermal (IR)
        </button>
        <button
          className="nav"
          onClick={() => {
            setSection('data');
            load('PIV');
          }}
        >
          <Wind size={17} /> Flow (PIV)
        </button>
        <button
          className="nav"
          onClick={() => {
            setSection('data');
            load('Anemometry');
          }}
        >
          <Gauge size={17} /> Anemometry
        </button>
        <div className="sidefoot">
          PINN + Surrogate Deployed
          <br />
          v0.2.0
        </div>
      </aside>

      <main className="main">
        <header>
          <div>
            <div className="eyebrow">TURBINE ENGINE / PHYSICS-INFORMED DIGITAL TWIN</div>
            <h1>AeroTwin Thermal & Stress Monitor</h1>
            <p>
              Inspect real-time PINN temperature &amp; von Mises thermal stress fields and predict
              over-temperature events before damage occurs.
            </p>
          </div>
          <div className={'status ' + (health === 'online' ? 'good' : 'bad')}>
            <span /> API {health}
          </div>
        </header>

        {error && (
          <div className="error" style={{ marginBottom: 16 }}>
            {error}
          </div>
        )}

        {section === 'turbine' && (
          <>
            <section className="cards">
              <div className="metric">
                <div className="metrichead">
                  Peak Temperature <Thermometer size={17} />
                </div>
                <strong>
                  {fieldData ? `${fieldData.summary.max_temp_K.toFixed(2)} K` : '—'}
                </strong>
                <small>
                  Mean: {fieldData ? `${fieldData.summary.mean_temp_K.toFixed(2)} K` : '—'}
                </small>
              </div>
              <div className="metric">
                <div className="metrichead">
                  Peak Von Mises Stress <Gauge size={17} />
                </div>
                <strong>
                  {fieldData ? `${fieldData.summary.max_stress_MPa.toFixed(2)} MPa` : '—'}
                </strong>
                <small>
                  Mean: {fieldData ? `${fieldData.summary.mean_stress_MPa.toFixed(2)} MPa` : '—'}
                </small>
              </div>
              <div className="metric">
                <div className="metrichead">
                  PINN Validation RMSE <Activity size={17} />
                </div>
                <strong>
                  {pinnStatus?.pinn_metrics
                    ? `${pinnStatus.pinn_metrics.synthetic_test_temperature_RMSE_K.toFixed(3)} K`
                    : '—'}
                </strong>
                <small>
                  MAE:{' '}
                  {pinnStatus?.pinn_metrics
                    ? `${pinnStatus.pinn_metrics.synthetic_test_temperature_MAE_K.toFixed(3)} K`
                    : '—'}
                </small>
              </div>
            </section>

            <section className="panel">
              <div className="paneltop">
                <div>
                  <h2>
                    <Sliders size={18} /> 3D Turbine Slice Controls (PINN Inference)
                  </h2>
                  <p>
                    Sweep normalized depth (z) and time (t) to evaluate the deployed thermal &amp;
                    thermoelastic PINN models.
                  </p>
                </div>
                <button className="refresh" onClick={() => evaluateField(sliceZ, sliceT)}>
                  <RefreshCw size={15} /> Recompute
                </button>
              </div>

              <div className="sliders">
                <label>
                  Depth z = <b>{Number(sliceZ).toFixed(2)}</b>
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.05"
                    value={sliceZ}
                    onChange={(e) => {
                      const val = parseFloat(e.target.value);
                      setSliceZ(val);
                      evaluateField(val, sliceT);
                    }}
                  />
                </label>
                <label>
                  Time t = <b>{Number(sliceT).toFixed(2)}</b>
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.05"
                    value={sliceT}
                    onChange={(e) => {
                      const val = parseFloat(e.target.value);
                      setSliceT(val);
                      evaluateField(sliceZ, val);
                      evaluateVolume(val);
                    }}
                  />
                </label>
              </div>

              {fieldData && (
                <>
                  <div className="heatmaps">
                    <HeatmapCanvas
                      grid={fieldData.temperature_K}
                      title="2D Temperature Slice (hover to inspect)"
                      unit="K"
                      colorFn={colorInferno}
                    />
                    <HeatmapCanvas
                      grid={fieldData.von_mises_stress_MPa}
                      title="2D Von Mises Stress Slice (hover to inspect)"
                      unit="MPa"
                      colorFn={colorViridis}
                    />
                  </div>

                  <div className="charttitle">
                    2D Centerline Profile (y = 0.5, x = 0 → 1)
                  </div>
                  <div className="chart" style={{ height: 240 }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={centerlineProfile}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#26364a" />
                        <XAxis dataKey="x" tick={{ fill: '#9caec3', fontSize: 11 }} />
                        <YAxis
                          yAxisId="temp"
                          tick={{ fill: '#ffb86c', fontSize: 11 }}
                          domain={['auto', 'auto']}
                        />
                        <YAxis
                          yAxisId="stress"
                          orientation="right"
                          tick={{ fill: '#59d5b2', fontSize: 11 }}
                        />
                        <Tooltip
                          contentStyle={{ background: '#101c2b', border: '1px solid #33465e' }}
                        />
                        <Legend />
                        <Line
                          yAxisId="temp"
                          type="monotone"
                          dataKey="temp_K"
                          name="Temperature (K)"
                          stroke="#ff9f43"
                          strokeWidth={2.5}
                          dot={false}
                        />
                        <Line
                          yAxisId="stress"
                          type="monotone"
                          dataKey="stress_MPa"
                          name="Von Mises Stress (MPa)"
                          stroke="#49c6a4"
                          strokeWidth={2}
                          dot={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </>
              )}
            </section>

            <section className="panel">
              <div className="paneltop">
                <div>
                  <h2>3D Turbine Engine Thermal &amp; Stress Visualization</h2>
                  <p>
                    Interactive 3D volumetric PINN field mapped onto a twisted turbine blade
                    geometry. Drag to orbit and switch between Temperature and Von Mises Stress.
                  </p>
                </div>
                <div className="tabs" style={{ margin: 0 }}>
                  <button
                    className={mode3D === 'temp' ? 'selected' : ''}
                    onClick={() => setMode3D('temp')}
                  >
                    3D Temperature (K)
                  </button>
                  <button
                    className={mode3D === 'stress' ? 'selected' : ''}
                    onClick={() => setMode3D('stress')}
                  >
                    3D Thermal Stress (MPa)
                  </button>
                </div>
              </div>
              {volumeData && <Turbine3DCanvas points={volumeData.points} mode={mode3D} />}
            </section>

            <section className="panel">
              <h2>Saved 2D PINN Diagnostic Plots</h2>
              <p>High-resolution 2D slices and convergence curves generated by the trained PINN.</p>
              <div className="plot-gallery">
                <img src={`${API}/api/results/temperature_slice.png`} alt="2D Temperature Slice" />
                <img
                  src={`${API}/api/results/von_mises_stress_slice.png`}
                  alt="2D Von Mises Stress Slice"
                />
              </div>
            </section>
          </>
        )}

        {section === 'predictor' && (
          <>
            {precursor && (
              <div className={`alert-banner risk-${precursor.risk_level.toLowerCase()}`}>
                <ShieldAlert size={20} />
                <div>
                  <b>
                    STATUS: {precursor.risk_level}
                    {precursor.time_to_critical_s !== null
                      ? ` · CRITICAL IN ${precursor.time_to_critical_s.toFixed(1)}s`
                      : precursor.time_to_warning_s !== null
                      ? ` · WARNING IN ${precursor.time_to_warning_s.toFixed(1)}s`
                      : ' · WITHIN SAFE ENVELOPE'}
                  </b>
                  <div>{precursor.recommendation}</div>
                </div>
              </div>
            )}

            <section className="cards">
              <div className="metric">
                <div className="metrichead">
                  Predicted Peak Temp <Thermometer size={17} />
                </div>
                <strong>
                  {precursor ? `${precursor.peak_predicted_temp_K.toFixed(1)} K` : '—'}
                </strong>
                <small>
                  Equilibrium: {precursor ? `${precursor.adiabatic_equilibrium_K} K` : '—'}
                </small>
              </div>
              <div className="metric">
                <div className="metrichead">
                  Predicted Peak Stress <Gauge size={17} />
                </div>
                <strong>
                  {precursor ? `${precursor.peak_predicted_stress_MPa.toFixed(1)} MPa` : '—'}
                </strong>
                <small>
                  Cooling η: {precursor ? precursor.film_cooling_effectiveness.toFixed(3) : '—'}
                </small>
              </div>
              <div className="metric">
                <div className="metrichead">
                  Pre-Cause Lead Time <ShieldAlert size={17} />
                </div>
                <strong>
                  {precursor?.time_to_warning_s !== null && precursor?.time_to_warning_s !== undefined
                    ? `${precursor.time_to_warning_s.toFixed(1)} s`
                    : 'No Breach'}
                </strong>
                <small>Horizon: {precursorForm.horizon_s} s</small>
              </div>
            </section>

            <section className="panel">
              <div className="paneltop">
                <div>
                  <h2>Pre-Cause Temperature &amp; Thermal Stress Forecaster</h2>
                  <p>
                    Predicts upcoming turbine temperature &amp; thermal stress before threshold
                    breach using the IR film-cooling surrogate + PINN thermoelastic coupling.
                  </p>
                </div>
                <button className="primary" onClick={() => runPrecursor(precursorForm)}>
                  <PlayCircle size={16} /> Forecast Trajectory
                </button>
              </div>

              <div className="form-grid">
                {[
                  ['blowing_ratio', 'Blowing Ratio (M)', 0.05],
                  ['mainstream_temp_K', 'Mainstream Temp (K)', 10],
                  ['coolant_temp_K', 'Coolant Temp (K)', 10],
                  ['current_temp_K', 'Current Blade Temp (K)', 5],
                  ['heating_rate_K_per_s', 'Thermal Ramp (K/s)', 0.5],
                  ['horizon_s', 'Forecast Horizon (s)', 5],
                  ['warning_threshold_K', 'Warning Limit (K)', 10],
                  ['critical_threshold_K', 'Critical Limit (K)', 10],
                ].map(([key, label, step]) => (
                  <label className="field" key={key}>
                    <span>{label}</span>
                    <input
                      type="number"
                      step={step}
                      value={precursorForm[key]}
                      onChange={(e) => {
                        const next = { ...precursorForm, [key]: parseFloat(e.target.value) || 0 };
                        setPrecursorForm(next);
                      }}
                    />
                  </label>
                ))}
              </div>

              {precursor && (
                <div className="chart" style={{ height: 290, marginTop: 18 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={precursor.trajectory}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#26364a" />
                      <XAxis
                        dataKey="time_s"
                        tick={{ fill: '#9caec3', fontSize: 11 }}
                        unit="s"
                      />
                      <YAxis
                        yAxisId="temp"
                        tick={{ fill: '#ffb86c', fontSize: 11 }}
                        domain={['auto', 'auto']}
                      />
                      <YAxis
                        yAxisId="stress"
                        orientation="right"
                        tick={{ fill: '#59d5b2', fontSize: 11 }}
                      />
                      <Tooltip contentStyle={{ background: '#101c2b', border: '1px solid #33465e' }} />
                      <Legend />
                      <ReferenceLine
                        yAxisId="temp"
                        y={precursorForm.warning_threshold_K}
                        stroke="#efb75e"
                        strokeDasharray="4 4"
                      />
                      <ReferenceLine
                        yAxisId="temp"
                        y={precursorForm.critical_threshold_K}
                        stroke="#f08080"
                        strokeDasharray="4 4"
                      />
                      <Line
                        yAxisId="temp"
                        type="monotone"
                        dataKey="predicted_temp_K"
                        name="Predicted Temp (K)"
                        stroke="#ff9f43"
                        strokeWidth={2.5}
                        dot={false}
                      />
                      <Line
                        yAxisId="stress"
                        type="monotone"
                        dataKey="predicted_stress_MPa"
                        name="Thermal Stress (MPa)"
                        stroke="#49c6a4"
                        strokeWidth={2}
                        dot={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
            </section>
          </>
        )}

        {section === 'data' && (
          <>
            <div className="notice">
              <AlertTriangle size={18} />
              <div>
                <b>Dataset scope:</b> Place experimental IR, PIV, or Anemometry CSV/TXT files in{' '}
                <code>data/raw/&lt;kind&gt;/</code>. When empty, synthetic film-cooling demo data
                is used.
              </div>
            </div>

            <section className="cards">
              {sets.map((s) => (
                <div className="metric" key={s.name}>
                  <div className="metrichead">
                    {s.name}
                    <Database size={17} />
                  </div>
                  <strong>{s.file_count}</strong>
                  <small>readable source files</small>
                  <div className="files">
                    {s.files.slice(0, 3).join(' · ') || 'Using synthetic demo fallback'}
                  </div>
                </div>
              ))}
            </section>

            <section className="panel">
              <div className="paneltop">
                <div>
                  <h2>Dataset explorer</h2>
                  <p>Choose a measurement source to inspect its columns and statistics.</p>
                </div>
                <button className="refresh" onClick={refresh}>
                  <RefreshCw size={15} /> Refresh
                </button>
              </div>
              <div className="tabs">
                {['IR', 'PIV', 'Anemometry'].map((k) => (
                  <button
                    className={kind === k ? 'selected' : ''}
                    onClick={() => load(k)}
                    key={k}
                  >
                    {k}
                  </button>
                ))}
              </div>
              {preview && (
                <>
                  <div className="summary">
                    <b>{preview.dataset}</b>
                    <span>{preview.rows.toLocaleString()} rows</span>
                    <span>{preview.columns.length} columns</span>
                  </div>
                  <div className="tablewrap">
                    <table>
                      <thead>
                        <tr>
                          {preview.columns.slice(0, 8).map((c) => (
                            <th key={c}>{c}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {preview.preview.slice(0, 8).map((r, i) => (
                          <tr key={i}>
                            {preview.columns.slice(0, 8).map((c) => (
                              <td key={c}>{r[c] === null ? '—' : String(r[c]).slice(0, 18)}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <div className="charttitle">Numeric column averages (overview)</div>
                  <div className="chart">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={chartData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#26364a" />
                        <XAxis dataKey="name" tick={{ fill: '#9caec3', fontSize: 11 }} />
                        <YAxis tick={{ fill: '#9caec3', fontSize: 11 }} />
                        <Tooltip
                          contentStyle={{ background: '#101c2b', border: '1px solid #33465e' }}
                        />
                        <Bar dataKey="mean" fill="#49c6a4" radius={[5, 5, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </>
              )}
            </section>

            <section className="panel model">
              <div>
                <div className="eyebrow">MACHINE LEARNING / SURROGATE</div>
                <h2>IR thermal surrogate</h2>
                <p>
                  Train a Polynomial + Random Forest baseline to estimate surface IR temperature and
                  film-cooling effectiveness from x/D, y/D, and blowing ratio.
                </p>
                <button className="primary" disabled={busy} onClick={trainIR}>
                  <PlayCircle size={17} />
                  {busy ? 'Working…' : 'Train IR baseline'}
                </button>
              </div>
              <div className="modelicon">
                <Flame size={48} />
                <span>IR</span>
              </div>
            </section>

            {train && (
              <section className="panel">
                <h2>
                  <CheckCircle2 size={18} /> Training results
                </h2>
                <p>
                  {train.train_rows.toLocaleString()} training rows ·{' '}
                  {train.test_rows.toLocaleString()} test rows
                </p>
                <div className="results">
                  {Object.entries(train.metrics).map(([target, m]) => (
                    <div className="result" key={target}>
                      <b>{target}</b>
                      <span>MAE: {m.MAE.toFixed(4)}</span>
                      <span>RMSE: {m.RMSE.toFixed(4)}</span>
                      <span>R²: {m.R2.toFixed(4)}</span>
                    </div>
                  ))}
                </div>
                <small>
                  {train.model} · saved to {train.saved_to}
                </small>
              </section>
            )}
          </>
        )}

        <footer>
          AeroTwin Digital Twin · PINN + Film-Cooling Surrogate · For engineering research &amp;
          validation
        </footer>
      </main>
    </div>
  );
}
