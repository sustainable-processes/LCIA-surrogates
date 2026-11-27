import pandas as pd
import numpy as np
import os
from datetime import datetime
from scipy.stats import qmc
from multiprocessing import Pool
import pythoncom
from Aspen_link2 import Aspen_simulation


# Define the input ranges
ranges = {'Waterlig_SPEC': (0.1, 0.2), 'Waterpulp_SPEC': (1, 3), 'LTW': (5, 10), 'RR_C1': (0.1, 2), 'n_stages_C1': (8, 20), 'Dryer_T': (50, 150), 'cellulose': (41, 46)}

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


def build_inputs(sample):
    """Map one LHS sample row onto the Aspen_simulation inputs"""
    inputs = {name: float(value) for name, value in zip(ranges.keys(), sample)}
    inputs['n_stages_C1'] = int(round(inputs['n_stages_C1']))  # stages must be whole numbers

    # Rescale the other biomass components so the composition sums to 100 %
    scale = (100 - inputs['cellulose']) / sum(base_biomass.values())
    inputs.update({comp: pct * scale for comp, pct in base_biomass.items()})
    return inputs


def run_aspen_simulation(task):
    """
    Worker function - runs one Aspen simulation in its own process.
    COM must be initialised in every worker process.
    """
    index, inputs = task
    pythoncom.CoInitialize()

    try:
        Aspen_output = Aspen_simulation(**inputs)
        outputs = dict(zip(output_names, Aspen_output))

    except Exception as e:
        # If simulation fails, log NaNs for results and 3 for the status codes
        outputs = {name: (3 if name in status_names else np.nan) for name in output_names}
        print(f"Run {index} failed: {e}", flush=True)

    finally:
        # Always uninitialise COM when done
        pythoncom.CoUninitialize()

    return {'Index': index, **inputs, **outputs}


if __name__ == '__main__':
    # Generate structured input data using Latin Hypercube Sampling for all inputs
    num_samples = 2000
    sampler = qmc.LatinHypercube(d=len(ranges))
    lb = np.array([val[0] for val in ranges.values()])
    ub = np.array([val[1] for val in ranges.values()])
    scaled_samples = qmc.scale(sampler.random(n=num_samples), lb, ub)
    tasks = [(index, build_inputs(sample)) for index, sample in enumerate(scaled_samples)]

    # Save next to this script, with a timestamp so earlier results are not overwritten
    script_directory = os.path.dirname(os.path.realpath(__file__))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_data_path = os.path.join(script_directory, f"Generated_results_Organsolv2_{timestamp}.csv")

    # One worker per Aspen licence
    num_workers = 2
    print(f"Running {num_samples} simulations on {num_workers} Aspen instances...")

    aspen_results = []
    with Pool(num_workers) as pool:
        # imap_unordered hands back each result as soon as it finishes
        for result in pool.imap_unordered(run_aspen_simulation, tasks):
            aspen_results.append(result)
            print(f"[{len(aspen_results)}/{num_samples}] Run {result['Index']} finished, Simulation_status = {result['Simulation_status']}", flush=True)

            # Save after every run so finished results are kept if the script stops early
            pd.DataFrame(aspen_results).sort_values('Index').to_csv(output_data_path, index=False)

    aspen_results_df = pd.DataFrame(aspen_results).sort_values('Index')
    print(f"Simulation results saved to {output_data_path}")
    print("Simulation_status counts (8 OK, 9 errors, 10 warnings, 3 Python/COM failure):")
    print(aspen_results_df['Simulation_status'].value_counts().sort_index())
