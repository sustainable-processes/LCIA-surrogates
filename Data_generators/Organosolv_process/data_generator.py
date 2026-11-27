import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import math
from scipy.interpolate import interp1d
from scipy.stats import qmc
from multiprocessing import Pool, cpu_count
from Aspen_link2 import Aspen_simulation

# Waterlig_SPEC,  # specification fro the amount of water for lignin precipication
# Waterpulp_SPEC, # specification fro the amount of water for pulp washing
# LTW,            # specification for the amount of organosolv liquor to biomass for reactor
# RR_C1,          # Reflux ratio for RECYCLING distillation column
# n_stages_C1,    # no. of stages for RECYCLING distillation column
# Dryer_T,        # Dryer temperature for lignin,
# cellulose,      # Mass fraction of cellulose in biomass


# Define the input ranges
ranges = {'Waterlig_SPEC': (0.1, 0.2), 'Waterpulp_SPEC': (1, 3), 'LTW': (5, 10), 'RR_C1': (0.1, 2), 'n_stages_C1': (8, 20), 'Dryer_T': (50, 150), 'cellulose': (41, 46)}

# Generate structured input data using Latin Hypercube Sampling for all inputs
num_samples = 2
sampler = qmc.LatinHypercube(d=len(ranges))
lb = np.array([val[0] for val in ranges.values()])
ub = np.array([val[1] for val in ranges.values()])
scaled_samples = qmc.scale(sampler.random(n=num_samples), lb, ub)

# Initialize results list
aspen_results = []

# Base biomass composition (mass %) of the other components, from the BIOMASS stream in the .bkp
# cellulose is sampled; these are rescaled so the total stays 100 %
base_biomass = {'extract': 7.3, 'galactan': 1.2, 'mannan': 10.4, 'xylan': 3.6, 'arabinan': 0.2, 'lignin': 27.6, 'ash': 0.3, 'salt': 7.8}

# Names of the values returned by Aspen_simulation, in the same order as its return line
output_names = ['Water_consumption', 'Ethanol_consumption', 'Acid_consumption', 'Lignin_mass', 'Cellulose_mass', 'Sugar_mass',
                'Lignin_frac', 'Cellulose_frac', 'Sugar_frac',
                'Pump_electricity', 'Reactor_duty', 'Cooler_duty', 'Heater_duty', 'Dryer_duty',
                'Reboiler_duty_C1', 'Condenser_duty_C1',
                'Simulation_status', 'Distill_status_C1', 'DS_WL_status', 'DS_WP_status', 'DS_LS_status', 'Error_blocks', 'LTW_actual']
status_names = ['Simulation_status', 'Distill_status_C1', 'DS_WL_status', 'DS_WP_status', 'DS_LS_status']  # convergence / error codes

# Run Aspen simulations in a loop for each LHS sample
for index, sample in enumerate(scaled_samples):
    # Map the sample row onto the input names
    inputs = dict(zip(ranges.keys(), sample))
    inputs['n_stages_C1'] = int(round(inputs['n_stages_C1']))  # stages must be whole numbers

    # Rescale the other biomass components so the composition sums to 100 %
    scale = (100 - inputs['cellulose']) / sum(base_biomass.values())
    inputs.update({comp: pct * scale for comp, pct in base_biomass.items()})

    # Call Aspen simulation function
    try:
        Aspen_output = Aspen_simulation(**inputs)
        outputs = dict(zip(output_names, Aspen_output))

    except Exception as e:
        # If simulation fails, log NaNs for results and 3 for the status codes
        outputs = {name: (3 if name in status_names else np.nan) for name in output_names}
        print(f"Run {index} failed: {e}")

    simulation_results = {'Index': index, **inputs, **outputs}
    print(simulation_results)

    # Append result
    aspen_results.append(simulation_results)

# Convert Aspen results (inputs + outputs) into a DataFrame
aspen_results_df = pd.DataFrame(aspen_results)

# Save the dataset including Aspen outputs
script_directory = os.path.dirname(os.path.realpath(__file__))  # save next to this script
output_data_path = os.path.join(script_directory, "Generated_results_Organsolv2.csv")
aspen_results_df.to_csv(output_data_path, index=False)

print(f"Simulation results saved to {output_data_path}")