import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from tensorflow.keras.models import load_model
import joblib


# Uncertainty Analysis for LCI: Monte Carlo sampling of inputs -> ANN -> LCA
# Generates random inputs, scales them, runs the saved ANN, computes LCI flows and LCA impacts,

# Paths relative to this script
script_directory = os.path.dirname(os.path.realpath(__file__))
model_dir = os.path.join(script_directory, "ANN_model")
np.random.seed(42)  # For reproducibility

# === Step 1: Define input ranges ===
input_bounds = {
    "Waterlig": (0.1, 0.2),
    "Waterpulp": (1, 3),
    "LTW": (5, 10),
    "Reflux Ratio": (0.1, 2),
    "No stages": (8, 20),
    "Dryer": (50, 150),
    "Cellulose": (41, 46)
}

integer_vars = ["No stages"]

N = 5000  # Number of Monte Carlo samples
inputs = pd.DataFrame()

# === Local (operating point) uncertainty analysis ===

frac_std = 0.05  # 5 % standard deviation

# Continuous variables (operating points)
operating_points = {
    "Waterlig": 0.2,  
    "Waterpulp": 2,
    "LTW": 10,
    "Reflux Ratio": 0.3,
    "Dryer": 125,
    "Cellulose": 41.6
}

integer_vars = {  "No stages": 12}

for var, bounds in input_bounds.items():

    if var in integer_vars:
        inputs[var] = np.full(N, integer_vars[var])

    elif var in operating_points:
        mean = operating_points[var]
        std_dev = frac_std * mean  # 5 % of the nominal value
        samples = np.random.normal(loc=mean, scale=std_dev, size=N)
        inputs[var] = samples

# load model
model = load_model(os.path.join(model_dir, "trained_ANN_model.h5"), compile=False)
x_scaler = joblib.load(os.path.join(model_dir, "x_scaler.save"))
y_scaler = joblib.load(os.path.join(model_dir, "y_scaler.save"))

# === Step 2: Predict ===
# Scalers were fitted on numpy arrays (no feature names)
X_scaled = x_scaler.transform(inputs.to_numpy(dtype=float))
Y_scaled = model.predict(X_scaled)
# The model was trained on log(output), so predictions are exp()'d back
Y_pred = np.exp(y_scaler.inverse_transform(Y_scaled))

# === Step 5: Construct LCI dataframe (per kg cellulose) ===
output_cols = [
    "Water_consumption", "Ethanol_consumption", "Acid_consumption",
    "Lignin_mass", "Cellulose_mass", "Sugar_mass",
    "Lignin_frac", "Cellulose_frac", "Sugar_frac",
    "Pump_electricity", "Reactor_duty", "Cooler_duty", "Heater_duty",
    "Reboiler_duty_C1", "Condenser_duty_C1",
]
prediction_df = pd.DataFrame(Y_pred, columns=output_cols)

# Constants
amount_of_biomass = 92592  # kg

# Derived inputs
Grinding_energy = amount_of_biomass / 1000 * 50 * 3.6  # MJ
Mixing_energy = amount_of_biomass * 0.016 * 3.6  # MJ

# Aspen flows are kg/hr and duties kW (x 3.6 -> MJ/hr), so hourly totals are divided by cellulose produced per hour
cellulose_produced = prediction_df["Cellulose_mass"] * prediction_df["Cellulose_frac"]  # kg/hr

LCI_df = pd.DataFrame({
    "Electricity (MJ/kg)": (Grinding_energy + Mixing_energy + prediction_df["Pump_electricity"] * 3.6) / cellulose_produced,  # grinding + mixing + pumps
    "Reactor (MJ/kg)": prediction_df["Reactor_duty"] * 3.6 / cellulose_produced,
    "Heater (MJ/kg)": prediction_df["Heater_duty"] * 3.6 / cellulose_produced,
    "Reboiler C1 (MJ/kg)": prediction_df["Reboiler_duty_C1"] * 3.6 / cellulose_produced,
    "Cooler (MJ/kg)": prediction_df["Cooler_duty"] * 3.6 / cellulose_produced,
    "Condenser C1 (MJ/kg)": prediction_df["Condenser_duty_C1"] * 3.6 / cellulose_produced,
    "Water (kg/kg)": prediction_df["Water_consumption"] / cellulose_produced,
    "Sulfuric Acid (kg/kg)": prediction_df["Acid_consumption"] / cellulose_produced,
    "Biomass (kg/kg)": amount_of_biomass / cellulose_produced,
    "Ethanol (kg/kg)": prediction_df["Ethanol_consumption"] / cellulose_produced,
})

def summarize_uncertainty(df, title):
    summary_rows = []
    for col in df.columns:
        values = df[col].to_numpy()
        mean_val = np.mean(values)
        std_val = np.std(values, ddof=1)
        ci_lower = np.percentile(values, 2.5)
        ci_upper = np.percentile(values, 97.5)
        ci_width = ci_upper - ci_lower
        ci_spread_pct = np.nan if np.isclose(mean_val, 0.0) else (ci_width / abs(mean_val)) * 100.0

        summary_rows.append({
            "Output": col,
            "Mean": mean_val,
            "Std": std_val,
            "CI_2.5%": ci_lower,
            "CI_97.5%": ci_upper,
            "CI_Width": ci_width,
            "CI_Spread_%_of_Mean": ci_spread_pct,
        })

    summary_df = pd.DataFrame(summary_rows)
    print(f"\n{title}")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return summary_df

# Uncertainty propagation through ANN outputs (before LCI conversion)
ann_output_summary = summarize_uncertainty(prediction_df[output_cols], "ANN Output Uncertainty Statistics")

# Uncertainty in final LCI outputs
lci_summary = summarize_uncertainty(LCI_df, "LCI Uncertainty Statistics")

# === Step 5: plot Results ===
lci_categories = LCI_df.columns.tolist()
fig, axes = plt.subplots(2, 5, figsize=(22, 9))
axes = axes.ravel()

for ax, cat in zip(axes, lci_categories):
    name, unit = cat.rsplit(" (", 1)  # e.g. "Electricity (MJ/kg)" -> "Electricity", "MJ/kg)"
    ax.hist(LCI_df[cat], bins=60, edgecolor="k", alpha=0.6)
    ax.set_title(name, fontsize=14)
    ax.set_xlabel(f"{unit.rstrip(')')} cellulose", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    # Plain tick values (no offset text) and few enough ticks that they don't overlap
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))

for ax in axes[len(lci_categories):]:
    ax.axis("off")

fig.tight_layout()
plt.show()