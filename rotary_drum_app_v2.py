import streamlit as st
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")
st.title("Rotary Drum Filter – Continuous Rotation Model (Polymath → Python)")

st.markdown("""
This web app reproduces the **Appendix B: Continuous Rotation Model for Rotary Drum Filters**
from Nancy Greencorn’s thesis, implemented in Python with Streamlit.  
You can adjust parameters and visualize how the filtration process behaves over time.
""")

st.sidebar.header("🔧 Model Parameters (inputs)")

# --- Flowrate: now input in m3/h, converted to m3/s internally ---
Qi_m3h = st.sidebar.number_input("Inlet Flowrate Qᵢ (m³/h)", min_value=0.0, value=216.0, step=1.0, format="%.2f")
Qi = float(Qi_m3h) / 3600.0  # convert to m³/s

# --- Other user inputs (removed upper bounds where requested) ---
Cs = st.sidebar.number_input("Solids Concentration Cₛ (g/m³)", min_value=0.0, value=4.99, step=0.01, format="%.4f")
rpm = st.sidebar.number_input("Drum Speed (rev/min)", 0.0, value=2.72, step=0.01, format="%.3f")
B = st.sidebar.number_input("Particle Surface Coefficient B (m²/g)", 0.0, value=0.09, step=0.01, format="%.4f")

# --- Drum geometry: diameter input (user asked to change radius -> diameter) ---
D = st.sidebar.number_input("Drum Diameter D (m)", min_value=0.0, value=1.194, step=0.01, format="%.4f")
R = D / 2.0
L = st.sidebar.number_input("Drum Length L (m)", min_value=0.0, value=1.22, step=0.01, format="%.4f")

# --- Additional parameters ---
alphas = st.sidebar.slider("Screen Ratio ψₛ", 0.01, 1.0, 0.582, step=0.01)
e0 = st.sidebar.slider("Initial Porosity ε₀", 0.01, 1.0, 0.55, step=0.01)
# Use the requested a0 and a1 for head loss calc (but keep a0/a1 fields for model if needed)
a0 = 0.28
a1 = 0.65

st.sidebar.markdown(f"- Using equation 3.12 constants: **a0 = {a0}**, **a1 = {a1}**")

n_elements = st.sidebar.slider("Number of Elements", 10, 200, 52)
t_final = st.sidebar.number_input("Simulation Time (s)", min_value=1, value=240, step=1)  # extended to 4 minutes default 240s

# --- Backwash settings ---
st.sidebar.header("🧼 Backwash settings")
backwash_interval = st.sidebar.number_input("Backwash interval (time between backwashes) (s)", min_value=0.0, value=180.0, step=1.0)
backwash_duration = st.sidebar.number_input("Backwash duration (s)", min_value=0.0, value=5.0, step=0.1)

# fraction submerged (fs) used to estimate number of submerged elements
fs = st.sidebar.number_input("Fraction of drum submerged fs", min_value=0.0, max_value=1.0, value=0.471, step=0.01)

# --- Show computed head loss on sidebar (using eq. 3.12) ---
st.sidebar.header("📐 Calculated (instant) values")

# Estimate number of submerged elements
n_submerged = max(1, int(round(fs * n_elements)))

# Avoid division by zero for porosity
eps = max(1e-6, e0)

# Estimate an average superficial velocity U (m/s) from Qi and submerged area approximation:
# approximate submerged area used for flow: alphas * (circumferential length submerged) * L
# circumferential length submerged ≈ 2*pi*R*fs
# so area ~ alphas * 2*pi*R*fs * L
# Superficial velocity estimate U_est = Qi / area
area_submerged = max(1e-9, alphas * 2 * np.pi * R * fs * L)
U_est = Qi / area_submerged  # m/s

g = 9.81
# Equation 3.12 (interpreted as): h + U^2/(2g) = a0*(U/eps) + a1*(U/eps)^2
# therefore head loss h = a0*(U/eps) + a1*(U/eps)**2 - U**2/(2*g)
head_loss_m = a0 * (U_est / eps) + a1 * (U_est / eps) ** 2 - (U_est ** 2) / (2 * g)

# Convert to millimetres for display
head_loss_mm = head_loss_m * 1000.0

st.sidebar.write(f"Estimated superficial velocity U (m/s): **{U_est:.5f}**")
st.sidebar.write(f"Estimated head loss (Eq.3.12) (mm): **{head_loss_mm:.3f}**")

st.sidebar.caption("Head loss calculated from Eq.3.12 using an estimated mean U = Qi / (α·circ_submerged·L). "
                   "This is an approximation for showing an initial head loss value; the full model computes local velocities per element.")

# --- Derived parameters used in the dynamic model ---
A = 2 * R * L + 1.295
pi = np.pi
w = 2 * pi * rpm / 60 if rpm != 0 else 0.0
dtheta = 2 * pi / n_elements if n_elements != 0 else 2 * pi / 52
tstop = pi / w if w != 0 else 0.0

def U_func(h_local, a0_local, a1_local):
    # using the same functional form as thesis (Eq.3.17 rearranged): U = 2*h / (a0 + sqrt(a0^2 + 4*h*a1))
    denom = (a0_local + np.sqrt(a0_local ** 2 + 4.0 * h_local * a1_local))
    denom = np.where(denom == 0, 1e-9, denom)
    return 2.0 * h_local / denom

def model(t, y):
    h = y[0]
    e = y[1:]
    n = len(e)
    U = np.zeros(n)

    for i in range(n):
        # element-specific activation based on rotation and submerged geometry (approx from Appendix B)
        if w == 0 or t < (tstop - dtheta * i / w):
            U[i] = 0.0
        else:
            # use the local U_func based on current h
            U_local = U_func(h, a0, a1)
            # superficial velocity over element scaled by local porosity and element exposed fraction
            U[i] = U_local * e[i] / 2.0

    Qo = alphas * R * L * dtheta * np.sum(U)
    deltaQ = 0.0 if t < tstop else (Qi - Qo)
    dhdt = deltaQ / A

    dedt = np.zeros(n)
    for i in range(n):
        if t < 0.1:
            dedt[i] = (e0 - e[i]) / 0.01
        else:
            dedt[i] = -B * Cs * U[i]
    return np.concatenate(([dhdt], dedt))

# --- Initial conditions ---
# Start water level from calculated head loss value after backwash interval finish as requested
# Use head_loss_m computed above as starting h (ensure non-negative)
h0 = max(0.0, head_loss_m)
y0 = np.concatenate(([h0], np.ones(n_elements) * e0))

t_span = (0, float(t_final))
t_eval = np.linspace(t_span[0], t_span[1], 400)

# Solve model
with st.spinner("Solving model..."):
    try:
        sol = solve_ivp(model, t_span, y0, t_eval=t_eval, rtol=1e-6, atol=1e-8)
        success = sol.success
    except Exception as ex:
        st.error(f"Solver error: {ex}")
        sol = None
        success = False

# --- Layout: show parameters and results ---
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Input summary")
    st.write(f"Qi = {Qi_m3h:.3f} m³/h  (={Qi:.6f} m³/s)")
    st.write(f"Cs = {Cs:.4f} g/m³")
    st.write(f"Drum diameter D = {D:.4f} m  (R = {R:.4f} m), L = {L:.4f} m")
    st.write(f"Backwash interval = {backwash_interval:.1f} s, duration = {backwash_duration:.1f} s")
    st.write(f"Start water level (from Eq3.12) = {h0:.6f} m ({h0*1000:.2f} mm)")

    if sol is not None and success:
        final_h = sol.y[0, -1]
        st.write(f"Sim finished successfully. Final h = {final_h:.6f} m ({final_h*1000:.2f} mm)")
    else:
        st.write("Simulation failed or did not run.")

with col2:
    st.subheader("Results plots")
    if sol is not None:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].plot(sol.t, sol.y[0], label="h (m)")
        ax[0].set_xlabel("Time (s)")
        ax[0].set_ylabel("Water level h (m)")
        ax[0].set_title("Water Level vs Time")
        ax[0].grid(True)

        mean_e = np.mean(sol.y[1:], axis=0)
        ax[1].plot(sol.t, mean_e, label="mean ε")
        ax[1].set_xlabel("Time (s)")
        ax[1].set_ylabel("Average porosity ε")
        ax[1].set_title("Porosity vs Time")
        ax[1].grid(True)

        st.pyplot(fig)
    else:
        st.info("No solution to plot.")

st.caption("Notes: head loss uses Eq.3.12 approximation and estimated U. The dynamic model uses the thesis' element-based approach (simplified).")