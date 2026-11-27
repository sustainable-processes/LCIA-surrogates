# LCIA-surrogates

Artificial neural network (ANN) surrogates of Aspen Plus process models, used for life cycle impact assessment (LCIA).

The workflow has five stages:

```
1. Process model  ->  2. Data generation  ->  3. ANN training  ->  4. ANN validation  ->  5. LCA
   (Aspen Plus)        (Python + Aspen)        (Keras)               (test set)            (surrogate)
```

Two processes are covered. The **organosolv process** has all its code, model and data; only the licensed impact factor values are left out. Most of the **Sonichem process** is confidential, so only part of its code is provided (see [Sonichem process](#sonichem-process)).

## Repository structure

| Folder | Content (organosolv) |
|---|---|
| `Process_models/Organosolv_process/` | Aspen Plus model (`.bkp`) |
| `Data_generators/Organosolv_process/` | Sampling scripts, Python-Aspen link, a copy of the model and the generated dataset |
| `ANN_training/Organosolv_process/` | Hyperparameter tuning, final training, a copy of the dataset, saved models and metrics |
| `LCA/Organosolv_process/` | LCA notebooks, uncertainty and sensitivity analysis, a copy of the final ANN and test set |

`Data_generators/`, `ANN_training/` and `LCA/` also have a `Sonichem_process/` subfolder.

## Requirements

- Python 3 with the packages in `requirements.txt`, plus Jupyter for the notebooks:

  ```bash
  pip install -r requirements.txt
  pip install jupyter
  ```

- **Data generation only:** Windows, a licensed Aspen Plus installation (the scripts call COM version `Apwn.Document.39.0`) and `pywin32`.

Stages 3 to 5 do not need Aspen because the generated dataset is included, so you can start at stage 3.

The versions in `requirements.txt` are minimums, not a pinned environment. The saved models are HDF5 (`.h5`) files and the scalers are `joblib` files, so a very different TensorFlow or scikit-learn version may warn or fail when loading them. Retraining (stage 3) recreates both.

## Quick start (no Aspen needed)

Run from the repository root:

```bash
python ANN_training/Organosolv_process/ANN_regression_process2_keras.py
python LCA/Organosolv_process/uncertainty_analysis.py
python LCA/Organosolv_process/sensitivity_analysis.py
```

Close each plot window to let the script continue. The training script overwrites files in `ANN_output_results_noDist/`. The two analysis scripts use the model copy in `LCA/Organosolv_process/ANN_model/` (see [Updating the model used for LCA](#updating-the-model-used-for-lca)).

## 1. Process model

`organosolv_benchmark_based_on_NRELcomponents_openloop_v6.bkp` is an open-loop organosolv model based on NREL components. The Python link reads the copy in `Data_generators/Organosolv_process/`; if you edit the model, replace that copy too.

Seven variables are sampled. They are the ANN inputs:

| Input | Meaning | Range | Set in Aspen |
|---|---|---|---|
| `Waterlig_SPEC` | Water for lignin precipitation (design-spec target) | 0.1 – 0.2 | Design spec `DS-WL` |
| `Waterpulp_SPEC` | Water for pulp washing (design-spec target) | 1 – 3 | Design spec `DS-WP` |
| `LTW` | Liquor-to-biomass ratio for the reactor (design-spec target) | 5 – 10 | Design spec `DS-LS` |
| `RR_C1` | Reflux ratio of the solvent recycling column | 0.1 – 2 | Block `B27` |
| `n_stages_C1` | Number of stages of that column (integer) | 8 – 20 | Block `B27` |
| `Dryer_T` | Lignin dryer temperature (°C) | 50 – 150 | Block `B15` |
| `cellulose` | Cellulose in the biomass (mass %) | 41 – 46 | Stream `BIOMASS` |

The other biomass components are rescaled from a base composition so that the total stays 100 %.

## 2. Data generation

Files in `Data_generators/Organosolv_process/`:

| File | Purpose |
|---|---|
| `Aspen_link2.py` | `Aspen_simulation()` opens the model through COM, sets the inputs, runs it and returns the outputs and convergence flags |
| `data_generator_pooling.py` | **Main generator.** Latin Hypercube Sampling, 2000 runs on parallel Aspen instances |
| `data_generator.py` | Serial version, set to 2 samples, useful for testing the Aspen link |
| `Data_2000_noDist.csv` | Dataset of 2000 runs used in this repository |

```bash
cd Data_generators/Organosolv_process
python data_generator_pooling.py
```

Before running:

- Set `num_workers` to the number of Aspen licences available (default 2).
- Set `num_samples` and `ranges` as required. If you change the ranges, also change them in `sensitivity_analysis.py`, `uncertainty_analysis.py` and `operating_point.ipynb`.
- `data_generator.py` writes `Generated_results_Organsolv2.csv` next to the script, overwriting any earlier file of that name.
- If your Aspen version differs, change the `Dispatch` string in `Aspen_link2.py`.

The pooled generator writes `Generated_results_Organsolv2_<timestamp>.csv` next to the script and saves after every run. The sampler has no fixed seed, so a new dataset will not match the included one exactly.

**To train on new data**, copy the CSV to `ANN_training/Organosolv_process/` and either rename it to `Data_2000_noDist.csv` or change the file name in both training scripts.

### Status columns

| Column | Values |
|---|---|
| `Simulation_status` | 8 OK, 9 errors, 10 warnings, 3 Python/COM failure |
| `Distill_status_C1` | 0 OK, 1 error, 2 warning, 3 Python/COM failure |
| `DS_WL_status`, `DS_WP_status`, `DS_LS_status` | 0 met, 2 not met, 3 Python/COM failure |
| `Error_blocks` | Names of blocks, design specs or convergence blocks that ended in error (empty if none) |

`Error_blocks` is also empty after a Python/COM failure, so filter on the status columns as well.

## 3. ANN training

Files are in `ANN_training/Organosolv_process/`. Both scripts:

1. Keep converged runs only: `Error_blocks` empty, `Simulation_status` 8 or 10, and all design specs met. The tuning script also requires `Distill_status_C1 == 0`. On the included data, both filters keep 1956 of 2000 runs.
2. Split the data 80/20 into training and test sets (`random_state=42`). The last 20 % of the training set is used for validation and early stopping.
3. Standardise the inputs. The outputs are **log-transformed** and then standardised.

The 15 outputs (flows in kg/h, duties in kW, fractions as mass fractions):

- Consumption: `Water_consumption`, `Ethanol_consumption`, `Acid_consumption`
- Product streams: `Lignin_mass`, `Cellulose_mass`, `Sugar_mass`, `Lignin_frac`, `Cellulose_frac`, `Sugar_frac`
- Energy: `Pump_electricity`, `Reactor_duty`, `Cooler_duty`, `Heater_duty`, `Reboiler_duty_C1`, `Condenser_duty_C1`

`Dryer_duty` is in the dataset but is not modelled: its block is a separator whose duty is numerical noise around zero.

### 3a. Hyperparameter tuning (optional)

```bash
python ANN_training/Organosolv_process/Hyperparameter_tunning.py
```

Bayesian optimisation with Keras Tuner (200 trials, two hidden layers) over activation, optimiser, L2 penalty, learning rate and layer sizes. Results go to `ANN_tuning_results_tuning_noDist/`; see `best_hyperparameters.csv` and `tuner_trials.csv`.

With `overwrite=False` the script **resumes the stored search**, and the included search is already complete. To search again, which is necessary after changing the data, set `overwrite=True`.

### 3b. Final training

```bash
python ANN_training/Organosolv_process/ANN_regression_process2_keras.py
```

The network is 7 inputs → 73 (tanh) → 31 (tanh) → 15 outputs, trained with Adam (learning rate 0.001), batch size 32 and early stopping. These values come from the tuning step and are typed into the script, so update them by hand if you re-tune. Unlike the tuning search, the final model has no L2 penalty.

Outputs in `ANN_output_results_noDist/`:

| File | Content |
|---|---|
| `trained_ANN_model.h5` | Trained network |
| `x_scaler.save`, `y_scaler.save` | Input and output scalers |
| `model_info.json` | Input and output column order |
| `ANN_MSE_R2_results.csv` | Test MSE and R² per output |
| `test_split.csv` | Unscaled test inputs and Aspen outputs (included in the repository as `test_split_noDist.csv`) |
| `Aspen_predictions_<date>.csv` | Test inputs, actual and predicted values |
| `loss_curve.png`, `*_prediction_histogram.png`, `prediction_hexbin_5x3.png` | Loss curve and parity plots |

### Using the trained model

Run from `ANN_training/Organosolv_process/`:

```python
import numpy as np
import joblib
from tensorflow.keras.models import load_model

d = "ANN_output_results_noDist"
model = load_model(f"{d}/trained_ANN_model.h5", compile=False)
x_scaler = joblib.load(f"{d}/x_scaler.save")
y_scaler = joblib.load(f"{d}/y_scaler.save")

# Order: Waterlig_SPEC, Waterpulp_SPEC, LTW, RR_C1, n_stages_C1, Dryer_T, cellulose
x = np.array([[0.15, 2.0, 7.5, 1.0, 14, 100, 43.5]])
y = np.exp(y_scaler.inverse_transform(model.predict(x_scaler.transform(x))))  # np.exp undoes the log
print(y)
```

The surrogate should only be used inside the sampled input ranges.

## 4. ANN validation

Validation uses the test set, which is not used for training, at two levels.

**Process outputs.** The training script prints training, validation and test MAE, MAPE and R², and saves per-output test metrics and parity plots. For the included final model, test R² is at least 0.993 for every output (`ANN_MSE_R2_results.csv`).

**LCA results.** The notebooks in `LCA/Organosolv_process/` compare the process model with the surrogate on the same test points. They need the [impact factors](#impact-factors).

| Notebook | Content |
|---|---|
| `plots_process_noDist.ipynb` | LCA from the Aspen outputs in `test_split_noDist.csv` |
| `plots_ANN_noDist.ipynb` | LCA from ANN predictions for the same inputs |
| `plots_combined_noDist.ipynb` | Direct comparison: distributions and spider charts |

The ANN and combined notebooks contain hard-coded row numbers (such as `sample_indices = [283, 308, 23, 377, 307]`) so that they show the same design points as the process-model quantiles. If the data, the split or the impact factors change, replace them with the rows selected in `plots_process_noDist.ipynb`.

### Updating the model used for LCA

The LCA code reads its own copy of the model and test set. After retraining, copy the new files across (from the repository root):

```bash
src=ANN_training/Organosolv_process/ANN_output_results_noDist
dst=LCA/Organosolv_process
cp $src/trained_ANN_model.h5 $src/x_scaler.save $src/y_scaler.save $dst/ANN_model/
cp $src/test_split.csv $dst/test_split_noDist.csv
```

## 5. Life cycle assessment

### Impact factors

`Impact_factors.csv` is a **template with empty values**: the characterisation factors (EF 3.0 method, ecoinvent 3.11 datasets) are not distributed. Fill them in using your own ecoinvent licence, keeping the row and column order. The column headers name the dataset required for each input. The LCA notebooks cannot give impact results until this is done.

The uncertainty and sensitivity scripts work on the life cycle inventory and do not need this file.

### Scripts and notebooks

The inventory is expressed per kg of cellulose produced (`Cellulose_mass × Cellulose_frac`), for a fixed biomass feed of 92,592 kg/h. Electricity includes grinding and mixing in addition to the pump power predicted by the ANN.

| File | Content | Needs impact factors |
|---|---|---|
| `uncertainty_analysis.py` | Monte Carlo (5000 samples) around an operating point (normal distributions with 5 % relative standard deviation, number of stages fixed), propagated to the inventory | No |
| `sensitivity_analysis.py` | Sobol first-order and total indices over the full input ranges (SALib) | No |
| `operating_point.ipynb` | Impacts at a single operating point, per kg cellulose and per kg biomass | Yes |
| `plots_*_noDist.ipynb` | Contribution, heatmap and comparison plots over the test set | Yes |

Open the notebooks with `LCA/Organosolv_process/` as the working directory because they use relative paths.

## Sonichem process

The code follows a similar workflow, but it is **incomplete and will not run as provided**.

| Folder | Provided | Not provided |
|---|---|---|
| `Process_models/` | Nothing | Aspen model |
| `Data_generators/` | Aspen link and sampling script | Model file, input data from the upstream step |
| `ANN_training/` | Training script, saved model, scalers and metrics | Training data and input column names |
| `LCA/` | Notebooks and impact factor template | Simulation results, impact factor values, uncertainty and sensitivity code |

## License

MIT, see [LICENSE](LICENSE).
