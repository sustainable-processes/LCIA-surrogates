import pandas as pd
#import Filtration_zh_no_plot as wf
import numpy as np
import os
import matplotlib.pyplot as plt
import math
from datetime import datetime
from scipy.interpolate import interp1d
#import reactor.Kinetics_GA_initials.two_CSTR_reactor_simulation as Two_CSTR
#from sklearn.neural_network import MLPRegressor
#from sklearn.model_selection import train_test_split, GridSearchCV
#from sklearn.metrics import mean_squared_errorp
from scipy.stats import qmc
from multiprocessing import Pool, cpu_count
from Python_Aspen_link.Python_Aspen import Aspen_simulation

# Load data from data_generator_no_Aspen output
input_data_path = "2nd_generated_no_Aspen_data.csv"
data = pd.read_csv(input_data_path)
data = data.reset_index().rename(columns={'index': 'Index'})
# Input: 'Value_L_to_S': (10, 20),  'Value_c_acid': (0.06, 0.14), 'Value_ratio_wash_to_L': (0.5, 2),  # Float
# 'Value_n1_washing_times': (2, 3), 'Value_n2_washing_times': (3, 5),  'Value_n3': (2, 4), 'Value_organic_to_pulp': (2, 3)

# Outpyt: 'Total_Water', 'Total_Electricity', 'Methanol_Organic_Wash1', 'MIBK_Organic_Wash1',
# 'Cellulose_Storage1_Cell', 'Cellulose_Storage1_Water', 'Cellulose_Storage1_MIBK', 'Cellulose_Storage1_Methanol',
# 'Methanol_S6_L1', 'MIBK_S6_L1', 'Water_S6_L1', 'Lig_S6_L1'


# List of stream names and components
stream_name = ['S6_L', 'Cellulose_Storage'] # stream_name = ['Feed', 'S1', 'S2', 'S3', 'S3_S', 'S3_L', 'W1','S4_S', 'S4_L', 'Organic_Wash', 'S6_L', 'Cellulose_Storage', 'W2', 'Dilute_sugars_dirty_continuous', 'Dilute_acid_dirty_continuous']
components = ['Cell', 'Lig', 'Hemi_S', 'Hemi_L', 'Glucose', 'Mannose', 'Nonmannose', 'HMF', 'Water','MIBK', 'Methanol', 'Acid']
# Create an empty DataFrame with components as rows and streams as columns
stream = pd.DataFrame(0.0, index=components, columns=stream_name)

# Define the input ranges
ranges = {'No_stages_values': (15, 40)}

params = {'Lig_dry_P': 0.1, 'Lig_dry_T_LB': 35, 'Lig_dry_T_UB': 55, 'Cell_dry_P': 1, 'Cell_dry_T_LB': 65, 'Cell_dry_T_UB': 115}

# Generate structured input data using Latin Hypercube Sampling for all inputs
num_samples = 20000
sampler = qmc.LatinHypercube(d=len(ranges))
lb = np.array([val[0] for val in ranges.values()])
ub = np.array([val[1] for val in ranges.values()])
scaled_samples = qmc.scale(sampler.random(n=num_samples), lb, ub)

# Initialize results list
aspen_results = []

# Run Aspen simulations in a loop for each row in the dataset
for index, row in data.iterrows():
    # Populate stream data from the input dataset
    stream.loc['Methanol', 'S6_L'] = row['Methanol_S6_L1']
    stream.loc['Water', 'S6_L'] = row['Water_S6_L1']
    stream.loc['MIBK', 'S6_L'] = row['MIBK_S6_L1']
    stream.loc['Lig', 'S6_L'] = row['Lig_S6_L1']

    stream.loc['Water', 'Cellulose_Storage'] = row['Cellulose_Storage1_Water']
    stream.loc['Methanol', 'Cellulose_Storage'] = row['Cellulose_Storage1_Methanol']
    stream.loc['MIBK', 'Cellulose_Storage'] = row['Cellulose_Storage1_MIBK']
    stream.loc['Cell', 'Cellulose_Storage'] = row['Cellulose_Storage1_Cell']

    # Generate a No_stage value from the Latin Hypercube Sampling
    no_stages = scaled_samples[index % num_samples][0]

    # Call Aspen simulation function
    try:
        # Try to run the Aspen simulation
        Aspen_output = Aspen_simulation(
            No_stage=no_stages,
            S6_L=stream['S6_L'],
            s_Cellulose_to_Storage1=stream['Cellulose_Storage'],
            **params
        )

        # If successful, store results
        simulation_results = {
            'Index': index,
            'No_stages': no_stages,
            'Energy_heat_methanol': Aspen_output[0],
            'Energy_cool_methanol': Aspen_output[1],
            'Energy_MIBK': Aspen_output[2],
            'Energy_dry_cellulose': Aspen_output[3],
            'Reflux_ratio': Aspen_output[10],
            'Simulation_Convergency': Aspen_output[6],
            'Simulation_error_message1': Aspen_output[7],
            'Simulation_error_message2': Aspen_output[8],
            'Distill_error_message2': Aspen_output[9],
        }
        print(simulation_results)

    except Exception as e:
        # If simulation fails, log NaNs and error info
        simulation_results = {
            'Index': index,
            'No_stages': no_stages,
            'Energy_heat_methanol': np.nan,
            'Energy_cool_methanol': np.nan,
            'Energy_MIBK': np.nan,
            'Energy_dry_cellulose': np.nan,
            'Reflux_ratio': np.nan,
            'Simulation_Convergency': 3,
            'Simulation_error_message1': 3,
            'Simulation_error_message2': 3,
            'Distill_error_message2': 3,
        }
        print(simulation_results)

    # Append result
    aspen_results.append(simulation_results)

# Convert Aspen results into a DataFrame
aspen_results_df = pd.DataFrame(aspen_results)

# Merge Aspen results with the original dataset using 'Index'
merged_data = pd.merge(data, aspen_results_df, on="Index", how="left")

# Save the merged dataset including Aspen outputs
output_data_path = "2nd_generated_Aspen_simulation_results.csv"
merged_data.to_csv(output_data_path, index=False)

print(f"Simulation results saved to {output_data_path}")