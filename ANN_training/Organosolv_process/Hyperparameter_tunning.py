import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras import regularizers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras.utils import set_random_seed
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
from datetime import datetime
import keras_tuner as kt
import joblib
import json
import os

set_random_seed(42)  # reproducible weights and splits

# Paths relative to this script
script_directory = os.path.dirname(os.path.realpath(__file__))
save_dir = os.path.join(script_directory, "ANN_tuning_results_tuning_noDist")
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
    (data["DS_WL_status"] == 0) & (data["DS_WP_status"] == 0) & (data["DS_LS_status"] == 0) &
    (data["Distill_status_C1"] == 0)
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

X = data[input_cols].values
Y = data[output_cols].values

# Split and scale
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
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


# Search space: 2-layer ANN (build) plus batch size, which is a fit() argument (fit)
class ANNHyperModel(kt.HyperModel):
    def build(self, hp):
        activation = hp.Choice("activation", ["relu", "tanh"])
        solver = hp.Choice("solver", ["adam", "sgd"])
        alpha = hp.Choice("alpha", [0.0001, 0.001, 0.01])  # L2 penalty
        learning_rate = hp.Choice("learning_rate", [0.001, 0.0001])
        layer1_units = hp.Int("layer1_units", min_value=5, max_value=80, step=1)
        layer2_units = hp.Int("layer2_units", min_value=5, max_value=80, step=1)

        l2_reg = regularizers.l2(alpha)
        model = Sequential([
            Input(shape=(X_train_scaled.shape[1],)),
            Dense(layer1_units, activation=activation, kernel_regularizer=l2_reg),
            Dense(layer2_units, activation=activation, kernel_regularizer=l2_reg),
            Dense(Y_train_scaled.shape[1])  # Output layer
        ])
        optimizer = Adam(learning_rate=learning_rate) if solver == "adam" else SGD(learning_rate=learning_rate)
        # val_loss includes the L2 penalty, so the search and early stopping use plain MSE instead
        model.compile(optimizer=optimizer, loss='mse', metrics=['mse'])
        return model

    def fit(self, hp, model, *args, **kwargs):
        return model.fit(*args, batch_size=hp.Choice("batch_size", [32]), **kwargs)


hypermodel = ANNHyperModel()

# Bayesian optimisation: a Gaussian process picks each new trial from the scores of the previous ones,
# so it needs far fewer trials than random search (the first 3 x n_hyperparameters trials are random)
tuner = kt.BayesianOptimization(
    hypermodel,
    objective=kt.Objective("val_mse", direction="min"),
    max_trials=200,
    executions_per_trial=1,
    seed=42,
    directory=os.path.join(save_dir, "keras_tuner_logs"),
    project_name="bayesian_search",
    overwrite=False  # resumes an interrupted search; set True to start again from scratch
)
tuner.search_space_summary()

# Early stopping
early_stop = EarlyStopping(monitor='val_mse', patience=20, restore_best_weights=True)

# Run hyperparameter search
tuner.search(
    X_train_scaled, Y_train_scaled,
    validation_split=0.2,
    epochs=500,
    callbacks=[early_stop],
    verbose=1
)
tuner.results_summary(num_trials=10)

# Save every trial's hyperparameters and score, best first
trials_df = pd.DataFrame([
    {"trial_id": t.trial_id, **t.hyperparameters.values, "val_mse": t.score}
    for t in tuner.oracle.trials.values()
]).sort_values("val_mse")
trials_df.to_csv(os.path.join(save_dir, "tuner_trials.csv"), index=False)

best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
print("\nBest hyperparameters:")
for key, value in best_hps.values.items():
    print(f"  {key}: {value}")

# Retrain the best configuration to get its loss history
model = hypermodel.build(best_hps)
history = hypermodel.fit(
    best_hps, model,
    X_train_scaled, Y_train_scaled,
    validation_split=0.2,
    epochs=500,
    callbacks=[early_stop],
    verbose=1
)

# Predict and evaluate on the original scale
Y_pred_scaled = model.predict(X_test_scaled)
Y_pred = np.exp(y_scaler.inverse_transform(Y_pred_scaled))
r2 = r2_score(Y_test, Y_pred)
mape = mean_absolute_percentage_error(Y_test, Y_pred) * 100

print(f"\n✅ Test R² Score (average over outputs): {r2:.4f}")
print(f"✅ Test MAPE (average over outputs): {mape:.2f}%")

# Save best hyperparameters with their test scores
best_params_df = pd.DataFrame([{**best_hps.values, "test_r2": r2, "test_mape": mape}])
best_params_df.to_csv(os.path.join(save_dir, "best_hyperparameters.csv"), index=False)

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
plt.title('Loss Curve (best hyperparameters)')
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
