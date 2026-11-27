import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import regularizers
from sklearn.metrics import mean_squared_error, r2_score
from datetime import datetime
import os
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# Load data
data = pd.read_csv("2nd_generated_Aspen_simulation_results_RR.csv")
# data cleaning: Remove rows with simulation or distillation issues
data = data[
    (data["Simulation_Convergency"] != 1) &
    (data["Simulation_error_message1"] != 1) &
    (data["Simulation_error_message2"] != 1) &
    (data["Distill_error_message2"] != 2)
]
# Define input/output columns
input_cols = []# Inputs were removed for confidentiality 
output_cols = [
    "Total_Water", "Total_Electricity", "Methanol_Organic_Wash1", "MIBK_Organic_Wash1",
    "Energy_heat_methanol", "Energy_cool_methanol",
    "Energy_MIBK", "Energy_dry_cellulose"
]

X = data[input_cols].values
Y = data[output_cols].values

# Split and scale
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, shuffle=False)
x_scaler = StandardScaler()
y_scaler = StandardScaler()
X_train_scaled = x_scaler.fit_transform(X_train)
X_test_scaled = x_scaler.transform(X_test)
Y_train_scaled = y_scaler.fit_transform(Y_train)
Y_test_scaled = y_scaler.transform(Y_test)

# Save for future use if needed
import joblib
joblib.dump(x_scaler, "ANN_output_results_RR/x_scaler.save")
joblib.dump(y_scaler, "ANN_output_results_RR/y_scaler.save")

# Define L2 regularization strength

l2_reg = regularizers.l2(0.0001)

# Define the ANN model (2-layer example)
model = Sequential([
    Dense(17, activation='relu', input_shape=(X_train_scaled.shape[1],), kernel_regularizer=l2_reg),
    Dense(66, activation='relu', kernel_regularizer=l2_reg),  # Comment this line for 1-layer model
    Dense(Y_train_scaled.shape[1])  # Output layer
])

model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

# Early stopping
early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)

# Fit model
history = model.fit(
    X_train_scaled, Y_train_scaled,
    validation_split=0.2,
    epochs=500,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# Predict and evaluate
Y_pred_scaled = model.predict(X_test_scaled)
Y_pred = y_scaler.inverse_transform(Y_pred_scaled)
mse = mean_squared_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)

print(f"\n✅ Test MSE: {mse:.4f}")
print(f"✅ Test R² Score: {r2:.4f}")

# Save results
results_df = pd.DataFrame(Y_pred, columns=output_cols)
results_df.to_csv(f"Aspen_predictions_RR_{datetime.now().strftime('%Y%m%d')}.csv", index=False)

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
plt.show()

# 🔍 Check prediction vs actual after inverse scaling
print("Sample Y_pred_scaled (first 3 rows):\n", Y_pred_scaled[:3])
print("Sample Y_pred (after inverse transform):\n", Y_pred[:3])
print("Sample Y_test:\n", Y_test[:3])

# 🔍 Check value ranges
for i, col in enumerate(output_cols):
    print(f"{col}: Predicted Min={Y_pred[:, i].min():.2f}, Max={Y_pred[:, i].max():.2f} | Actual Min={Y_test[:, i].min():.2f}, Max={Y_test[:, i].max():.2f}")

# Directory to save everything
save_dir = "ANN_output_results_RR"
os.makedirs(save_dir, exist_ok=True)

for i, col in enumerate(output_cols):
    plt.figure(figsize=(6, 5))
    plt.scatter(Y_test[:, i], Y_pred[:, i], alpha=0.7)
    plt.plot([Y_test[:, i].min(), Y_test[:, i].max()],
             [Y_test[:, i].min(), Y_test[:, i].max()], 'r--', linewidth=2)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(f"Prediction vs Actual: {col}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{col}_prediction_plot.png"))
    plt.close()

# --- 1. Compute R² and MSE per output ---
metrics = []
for i, col in enumerate(output_cols):
    mse = mean_squared_error(Y_test[:, i], Y_pred[:, i])
    r2 = r2_score(Y_test[:, i], Y_pred[:, i])
    metrics.append({'Output': col, 'Test_MSE': mse, 'Test_R2': r2})

    fig, axs = plt.subplots(1,1, figsize = (7,5))
    im0 = axs.hexbin(Y_test[:, i], Y_pred[:, i], mincnt = 1)
    axs.axline((Y_test[:, i].min(), Y_test[:, i].min()), slope = 1, c = 'r', alpha = 0.3)
    axs.set_title(f" {col} $R^2$ = {r2:.3f}")
    axs.set_xlabel('Actual')
    axs.set_ylabel('Predicted')
    cb = fig.colorbar(im0, ax = axs)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{col}_prediction_histogram.png"))
    plt.close()

 # Convert to DataFrame
metrics_df = pd.DataFrame(metrics)

# --- 2. Save as CSV ---
csv_path = os.path.join(save_dir, "ANN_MSE_R2_results.csv")
metrics_df.to_csv(csv_path, index=False)
print(f"✅ Metrics saved to: {csv_path}")

# --- 3. Save model ---
from tensorflow.keras.models import load_model
model_path = os.path.join(save_dir, "trained_ANN_model.h5")
model.save(model_path)
print(f"✅ Model saved to: {model_path}")