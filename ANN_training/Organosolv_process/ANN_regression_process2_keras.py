import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import set_random_seed
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from datetime import datetime
import joblib
import json
import os

set_random_seed(42)  # reproducible weights and splits

# Paths relative to this script
script_directory = os.path.dirname(os.path.realpath(__file__))
save_dir = os.path.join(script_directory, "ANN_output_results_noDist")
os.makedirs(save_dir, exist_ok=True)

# Load data
data = pd.read_csv(os.path.join(script_directory, "Data_2000_noDist.csv"))

# data cleaning: keep only runs where Aspen converged
# - Error_blocks empty: no block, design spec or convergence block (e.g. CV-1) ended in error
# - Simulation_status 8 (OK) or 10 (warnings only, e.g. B18 pump inlet)
# - design specs met (0) and both columns converged (0)
data = data[
    data["Error_blocks"].isna() &
    data["Simulation_status"].isin([8, 10]) &
    (data["DS_WL_status"] == 0) & (data["DS_WP_status"] == 0) & (data["DS_LS_status"] == 0)
]
print(f"Rows after cleaning: {len(data)}")

# Define input/output columns
input_cols = [
    "Waterlig_SPEC", "Waterpulp_SPEC", "LTW", "RR_C1", "n_stages_C1",
     "Dryer_T", "cellulose"
]
# Dryer_duty is left out: B16 is a Sep block, so its duty is numerical noise around zero
output_cols = [
    "Water_consumption", "Ethanol_consumption", "Acid_consumption",
    "Lignin_mass", "Cellulose_mass", "Sugar_mass", 
    "Lignin_frac", "Cellulose_frac", "Sugar_frac",
    "Pump_electricity","Reactor_duty", "Cooler_duty", "Heater_duty",
    "Reboiler_duty_C1", "Condenser_duty_C1"
]

# Custom display names for the 5x3 subfigures (same order as output_cols; units as in Aspen_link2.py)
display_names = [
    "Water consumption (kg/h)", "Ethanol consumption (kg/h)", "Sulfuric acid consumption (kg/h)",
    "Lignin stream (kg/h)", "Cellulose stream (kg/h)", "Sugar stream (kg/h)",
    "Lignin mass fraction (-)", "Cellulose mass fraction (-)", "Sugar mass fraction (-)",
    "Pump electricity (kW)", "Reactor duty (kW)", "Cooler duty (kW)",
    "Heater duty (kW)", "Reboiler duty C1 (kW)", "Condenser duty C1 (kW)",
]
assert len(display_names) == len(output_cols), "display_names must match output_cols one-to-one"

X = data[input_cols].values
Y = data[output_cols].values

# Split and scale
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Save the test split (unscaled inputs and outputs)
pd.concat([
    pd.DataFrame(X_test, columns=input_cols),
    pd.DataFrame(Y_test, columns=output_cols),
], axis=1).to_csv(os.path.join(save_dir, "test_split.csv"), index=False)

x_scaler = StandardScaler()
y_scaler = StandardScaler()
X_train_scaled = x_scaler.fit_transform(X_train)
X_test_scaled = x_scaler.transform(X_test)
# Outputs span up to ~90x (Heater_duty), so train on log(output); predictions are exp()'d back
Y_train_scaled = y_scaler.fit_transform(np.log(Y_train))
Y_test_scaled = y_scaler.transform(np.log(Y_test))

# Save scalers and column info for later use (predictions need np.exp(y_scaler.inverse_transform(...)))
joblib.dump(x_scaler, os.path.join(save_dir, "x_scaler.save"))
joblib.dump(y_scaler, os.path.join(save_dir, "y_scaler.save"))
with open(os.path.join(save_dir, "model_info.json"), "w") as f:
    json.dump({"input_cols": input_cols, "output_cols": output_cols, "log_outputs": True}, f, indent=2)

# Define the ANN model (2-layer example)
model = Sequential([
    Dense(73, activation='tanh', input_shape=(X_train_scaled.shape[1],)),
    Dense(31, activation='tanh'),  # Comment this line for 1-layer model
    Dense(Y_train_scaled.shape[1])  # Output layer
])

model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

# Early stopping
early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)

# Fit model
val_fraction = 0.2
history = model.fit(
    X_train_scaled, Y_train_scaled,
    validation_split=val_fraction,
    epochs=500,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# Predict and evaluate on the original scale
# validation_split holds out the last rows of X_train (unshuffled), so slice the same rows here
split_at = int(len(X_train_scaled) * (1 - val_fraction))
Y_train_pred_scaled = model.predict(X_train_scaled[:split_at])
Y_val_pred_scaled = model.predict(X_train_scaled[split_at:])
Y_test_pred_scaled = model.predict(X_test_scaled)

Y_train_pred = np.exp(y_scaler.inverse_transform(Y_train_pred_scaled))
Y_val_pred = np.exp(y_scaler.inverse_transform(Y_val_pred_scaled))
Y_test_pred = np.exp(y_scaler.inverse_transform(Y_test_pred_scaled))

Y_train_original = Y_train[:split_at]
Y_val_original = Y_train[split_at:]
Y_test_original = Y_test

# Keep a test-prediction alias for the rest of the script
Y_pred = Y_test_pred

train_mae = mean_absolute_error(Y_train_original, Y_train_pred, multioutput='uniform_average')
val_mae = mean_absolute_error(Y_val_original, Y_val_pred, multioutput='uniform_average')
test_mae = mean_absolute_error(Y_test_original, Y_test_pred, multioutput='uniform_average')

train_r2 = r2_score(Y_train_original, Y_train_pred, multioutput='uniform_average')
val_r2 = r2_score(Y_val_original, Y_val_pred, multioutput='uniform_average')
test_r2 = r2_score(Y_test_original, Y_test_pred, multioutput='uniform_average')

train_mape = np.mean(np.abs((Y_train_original - Y_train_pred) / Y_train_original)) * 100
val_mape = np.mean(np.abs((Y_val_original - Y_val_pred) / Y_val_original)) * 100
test_mape = np.mean(np.abs((Y_test_original - Y_test_pred) / Y_test_original)) * 100

print(f"\n✅ Train MAE: {train_mae:.4f}")
print(f"✅ Train MAPE: {train_mape:.4f}%")
print(f"✅ Train R² Score: {train_r2:.4f}")
print(f"✅ Validation MAE: {val_mae:.4f}")
print(f"✅ Validation MAPE: {val_mape:.4f}%")
print(f"✅ Validation R² Score: {val_r2:.4f}")
print(f"✅ Test MAE: {test_mae:.4f}")
print(f"✅ Test MAPE: {test_mape:.4f}%")
print(f"✅ Test R² Score: {test_r2:.4f}")

# Save test-set inputs, actual and predicted outputs
results_df = pd.concat([
    pd.DataFrame(X_test, columns=input_cols),
    pd.DataFrame(Y_test, columns=[f"{c}_actual" for c in output_cols]),
    pd.DataFrame(Y_pred, columns=[f"{c}_pred" for c in output_cols]),
], axis=1)
results_df.to_csv(os.path.join(save_dir, f"Aspen_predictions_{datetime.now().strftime('%Y%m%d')}.csv"), index=False)

# Plot loss curve
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "loss_curve.png"))
plt.show()

# 🔍 Check value ranges
for i, col in enumerate(output_cols):
    print(f"{col}: Predicted Min={Y_pred[:, i].min():.2f}, Max={Y_pred[:, i].max():.2f} | Actual Min={Y_test[:, i].min():.2f}, Max={Y_test[:, i].max():.2f}")

# --- 1. Parity plots and per-output metrics ---
metrics = []
for i, col in enumerate(output_cols):
    mse = mean_squared_error(Y_test[:, i], Y_pred[:, i])
    r2 = r2_score(Y_test[:, i], Y_pred[:, i])
    metrics.append({'Output': col, 'Test_MSE': mse, 'Test_R2': r2})

    fig, axs = plt.subplots(1, 1, figsize=(7, 5))
    im0 = axs.hexbin(Y_test[:, i], Y_pred[:, i], mincnt=1)
    axs.axline((Y_test[:, i].min(), Y_test[:, i].min()), slope=1, c='r', alpha=0.3)
    axs.set_title(f" {col} $R^2$ = {r2:.3f}")
    axs.set_xlabel('Actual')
    axs.set_ylabel('Predicted')
    cb = fig.colorbar(im0, ax=axs)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{col}_prediction_histogram.png"))
    plt.close()

# --- 1b. Combined 5x3 hexbin figure (all outputs) ---
fig, axs = plt.subplots(5, 3, figsize=(15, 20))
axs = axs.flatten()

for i, col in enumerate(output_cols):
    ax = axs[i]
    im0 = ax.hexbin(Y_test[:, i], Y_pred[:, i], mincnt=1, gridsize=60, cmap='viridis')
    ax.axline((Y_test[:, i].min(), Y_test[:, i].min()), slope=1, c='r', alpha=0.5, lw=1.5, label='Ideal')

    ax.set_title(display_names[i], fontsize=10, pad=6)
    ax.set_xlabel('Actual')
    ax.set_ylabel('Predicted')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))  # keeps long tick values (e.g. 400000) from overlapping
    ax.grid(True)

    ax.text(
        0.05, 0.95,
        f"$R^2$ = {metrics[i]['Test_R2']:.3f}",
        transform=ax.transAxes,
        verticalalignment='top',
        horizontalalignment='left',
        fontsize=9,
        bbox=dict(boxstyle='square', facecolor='white', edgecolor='black', alpha=0.8, pad=0.4)
    )

    fig.colorbar(im0, ax=ax, shrink=0.85)

plt.tight_layout()
plt.savefig(os.path.join(save_dir, "prediction_hexbin_5x3.png"), dpi=300, bbox_inches='tight')
plt.show()
plt.close()

# Convert to DataFrame
metrics_df = pd.DataFrame(metrics)
print(metrics_df.round(4).to_string(index=False))

# --- 2. Save as CSV ---
csv_path = os.path.join(save_dir, "ANN_MSE_R2_results.csv")
metrics_df.to_csv(csv_path, index=False)
print(f"✅ Metrics saved to: {csv_path}")

# --- 3. Save model ---
model_path = os.path.join(save_dir, "trained_ANN_model.h5")
model.save(model_path)
print(f"✅ Model saved to: {model_path}")
