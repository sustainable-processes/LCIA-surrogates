# Sobol indices calculation (Organosolv process 2, no distillation)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import joblib
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol

# Paths relative to this script
script_directory = os.path.dirname(os.path.realpath(__file__))
model_dir = os.path.join(script_directory, "ANN_model")

# === Step 0: Load ANN model and scalers ===
model = load_model(os.path.join(model_dir, "trained_ANN_model.h5"), compile=False)
x_scaler = joblib.load(os.path.join(model_dir, "x_scaler.save"))
y_scaler = joblib.load(os.path.join(model_dir, "y_scaler.save"))

# === Step 1: Define input ranges  ===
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

# === Step 2: Prepare SALib problem definition ===
problem = {
    'num_vars': len(input_bounds),
    'names': list(input_bounds.keys()),
    'bounds': [input_bounds[name] for name in input_bounds]
}

# === Step 3: Generate Sobol samples ===
N = 2048  
param_values = sobol_sample.sample(problem, N, calc_second_order=True, seed=42)

# Convert samples to DataFrame with proper column names
inputs_df = pd.DataFrame(param_values, columns=problem['names'])

# Handle integer variables by rounding and casting
for name in integer_vars:
    if name in inputs_df.columns:
        inputs_df[name] = np.round(inputs_df[name]).astype(int)

# === Step 4: Scale inputs and run ANN ===
# Scalers were fitted on numpy arrays (no feature names)
X_scaled = x_scaler.transform(inputs_df[problem['names']].to_numpy(dtype=float))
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
    "Electricity": (Grinding_energy + Mixing_energy + prediction_df["Pump_electricity"] * 3.6) / cellulose_produced,  # grinding + mixing + pumps
    "Reactor": prediction_df["Reactor_duty"] * 3.6 / cellulose_produced,
    "Heater": prediction_df["Heater_duty"] * 3.6 / cellulose_produced,
    "Reboiler C1": prediction_df["Reboiler_duty_C1"] * 3.6 / cellulose_produced,
    "Cooler": prediction_df["Cooler_duty"] * 3.6 / cellulose_produced,
    "Condenser C1": prediction_df["Condenser_duty_C1"] * 3.6 / cellulose_produced,
    "Water": prediction_df["Water_consumption"] / cellulose_produced,
    "Sulfuric Acid": prediction_df["Acid_consumption"] / cellulose_produced,
    "Biomass": amount_of_biomass / cellulose_produced,
    "Ethanol": prediction_df["Ethanol_consumption"] / cellulose_produced,
})

# Use actual LCI_df columns to avoid indexing mismatches
lci_categories = LCI_df.columns.tolist()

# Input names used on the x-axis
variables = problem['names']

# === Step 6: Perform Sobol analysis per LCI category ===
sobol_results = {}

for i, cat in enumerate(lci_categories):
    Y = LCI_df.iloc[:, i].to_numpy(dtype=float)
    Si = sobol.analyze(problem, Y, calc_second_order=True, print_to_console=False)
    sobol_results[cat] = Si

    plt.figure(figsize=(10, 5))
    x = np.arange(problem['num_vars'])

    # Safely extract Sobol indices
    s1 = Si.get('S1')
    st = Si.get('ST')

    if s1 is not None and st is not None and len(s1) == problem['num_vars']:
        plt.bar(x - 0.15, s1, width=0.3, label='First-order', color = "steelblue")
        plt.bar(x + 0.15, st, width=0.3, label='Total-order', color = "tomato")
    else:
        plt.text(0.5, 0.5, 'Sobol indices unavailable', ha='center')

    plt.xticks(x, variables, rotation=45, ha="right", fontsize = 12)
    plt.yticks(fontsize = 12)
    plt.ylabel('Sobol index', fontsize = 14)
    plt.xlabel('Inputs', fontsize = 14)
    plt.title(f"Sobol Sensitivity Indices for {cat}", fontsize = 14)
    plt.legend(fontsize = 12)
    plt.tight_layout()
    plt.show()
