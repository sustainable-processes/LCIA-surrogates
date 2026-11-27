import win32com.client as win32
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import os
import time

def Aspen_simulation(
        Waterlig_SPEC,  # specification fro the amount of water for lignin precipication
        Waterpulp_SPEC, # specification fro the amount of water for pulp washing
        LTW,            # specification for the amount of organosolv liquor to biomass for reactor
        RR_C1,          # Reflux ratio for RECYCLING distillation column
        n_stages_C1,    # no. of stages for RECYCLING distillation column
        Dryer_T,       # Dryer temperature for lignin,
        cellulose,      # Mass fraction of cellulose in biomass
        extract,        # Mass fraction of extractives in biomass
        galactan,       # Mass fraction of galactan in biomass
        mannan,         # Mass fraction of mannan in biomass
        xylan,          # Mass fraction of xylan in biomass
        arabinan,       # Mass fraction of arabinan in biomass
        lignin,         # Mass fraction of lignin in biomass
        ash,            # Mass fraction of ash in biomass
        salt            # Mass fraction of NACL in biomass
):

    aspen = win32.Dispatch('Apwn.Document.39.0')

    script_directory = os.path.dirname(os.path.realpath(__file__))
    file_path = os.path.join(script_directory, 'organosolv_benchmark_based_on_NRELcomponents_openloop_v6.bkp')
    aspen.InitFromArchive2(file_path)

    aspen.Visible = False # Ture or False
    # Use raw strings (r"") or double backslashes (\\)
    aspen.Tree.FindNode(r"\Data\Flowsheeting Options\Design-Spec\DS-WL\Input\EXPR2").Value = Waterlig_SPEC  # target for DS-WL
    aspen.Tree.FindNode(r"\Data\Flowsheeting Options\Design-Spec\DS-WP\Input\EXPR2").Value = Waterpulp_SPEC # target for DS-WP
    aspen.Tree.FindNode(r"\Data\Flowsheeting Options\Design-Spec\DS-LS\Input\EXPR2").Value = LTW            # target for DS-LS
    aspen.Tree.FindNode(r"\Data\Blocks\B27\Input\BASIS_RR").Value = RR_C1                                   # Reflux ratio for RECYCLING distillation column
    aspen.Tree.FindNode(r"\Data\Blocks\B27\Input\NSTAGE").Value = n_stages_C1                               # no. of stages for RECYCLING distillation column
    aspen.Tree.FindNode(r"\Data\Blocks\B15\Input\TEMP").Value = Dryer_T                                     # dryer temperature

    # Biomass composition (CISOLID substream, mass %, should sum to 100)
    biomass_comp = {
        'CELLULOS': cellulose,
        'EXTRACT':  extract,
        'GALACTAN': galactan,
        'MANNAN':   mannan,
        'XYLAN':    xylan,
        'ARABINAN': arabinan,
        'LIGNIN':   lignin,
        'ASH':      ash,
        'NACL':     salt,
    }
    for comp, pct in biomass_comp.items():
        aspen.Tree.FindNode(rf"\Data\Streams\BIOMASS\Input\FLOW\CISOLID\{comp}").Value = pct

    # Run the simulation
    aspen.Engine.Run2()
    time.sleep(0.5) # Pause execution for 0.5 seconds

    Simulation_status = aspen.Tree.FindNode(r"\Data\Results Summary\Run-Status\Output\UOSSTAT2").Value  # 8 OK; 9 errors; 10 warnings
    Distill_status_C1 = aspen.Tree.FindNode(r"\Data\Blocks\B27\Output\BLKSTAT").Value  # 0 OK; 1 error; 2 warning
    DS_WL_status = aspen.Tree.FindNode(r"\Data\Flowsheeting Options\Design-Spec\DS-WL\Output\BLKSTAT").Value  # 0 met; 2 not met
    DS_WP_status = aspen.Tree.FindNode(r"\Data\Flowsheeting Options\Design-Spec\DS-WP\Output\BLKSTAT").Value
    DS_LS_status = aspen.Tree.FindNode(r"\Data\Flowsheeting Options\Design-Spec\DS-LS\Output\BLKSTAT").Value

    # Names of blocks / design specs / convergence blocks that ended with errors (BLKSTAT = 1)
    error_blocks = []
    for folder in [r"\Data\Blocks", r"\Data\Flowsheeting Options\Design-Spec", r"\Data\Convergence\Convergence"]:
        parent = aspen.Tree.FindNode(folder)
        if parent is None:
            continue
        for item in parent.Elements:
            stat = aspen.Tree.FindNode(rf"{folder}\{item.Name}\Output\BLKSTAT")
            if stat is not None and stat.Value == 1:
                error_blocks.append(item.Name)
    Error_blocks = ';'.join(error_blocks)


    Water_consumption = sum(aspen.Tree.FindNode(rf"\Data\Streams\{s}\Output\MASSFLOW\MIXED\H2O").Value for s in ['WATER', 'WATERLIG', 'S1'])     # Total fresh water consumption = WATER + WATERLIG + S1 kg/hr
    Ethanol_consumption = aspen.Tree.FindNode(r"\Data\Streams\ETOH\Output\MASSFLOW\MIXED\ETHANOL").Value  # Total ethanol consumption kg/hr
    Acid_consumption = aspen.Tree.FindNode(r"\Data\Streams\ACID\Output\MASSFLOW\MIXED\H2SO4").Value  # Total acid consumption kg/hr
    Lignin_mass = aspen.Tree.FindNode(r"\Data\Streams\LIGNIN\Output\MASSFLMX\MIXED").Value + aspen.Tree.FindNode(r"\Data\Streams\LIGNIN\Output\MASSFLMX\CISOLID").Value  # Total mass flow of LIGNIN stream = MIXED + CISOLID kg/hr
    Cellulose_mass = aspen.Tree.FindNode(r"\Data\Streams\CELLULOS\Output\MASSFLMX\MIXED").Value + aspen.Tree.FindNode(r"\Data\Streams\CELLULOS\Output\MASSFLMX\CISOLID").Value  # Total mass flow of CELLULOS stream = MIXED + CISOLID kg/hr
    Sugar_mass = aspen.Tree.FindNode(r"\Data\Streams\S18\Output\MASSFLMX\MIXED").Value + aspen.Tree.FindNode(r"\Data\Streams\S18\Output\MASSFLMX\CISOLID").Value  # Total mass flow of S18 (SUGAR stream, bottoms of RECYCLING column) = MIXED + CISOLID kg/hr
    Sugar_frac = sum(aspen.Tree.FindNode(rf"\Data\Streams\S18\Output\MASSFLOW\MIXED\{c}").Value for c in ['XYLOSE', 'GLUCOSE', 'GALACTOS', 'MANNOSE', 'ARABINOS']) / Sugar_mass  # Total mass fraction of dissolved sugars (+ ethanol) in S18
    Lignin_frac = (aspen.Tree.FindNode(r"\Data\Streams\LIGNIN\Output\MASSFLOW\CISOLID\LIGNIN").Value + aspen.Tree.FindNode(r"\Data\Streams\LIGNIN\Output\MASSFLOW\MIXED\LIGNIN").Value) / Lignin_mass  # Mass fraction of lignin in LIGNIN stream
    Cellulose_frac = aspen.Tree.FindNode(r"\Data\Streams\CELLULOS\Output\MASSFLOW\CISOLID\CELLULOS").Value / Cellulose_mass  # Mass fraction of cellulose in CELLULOS stream
    Pump_electricity = sum(aspen.Tree.FindNode(rf"\Data\Blocks\{b}\Output\WNET").Value for b in ['B9', 'B10', 'B18'])  # Total pump electricity = B9 + B10 + B18 #kW
    Reactor_duty = sum(aspen.Tree.FindNode(rf"\Data\Blocks\{b}\Output\QCALC").Value for b in ['B11', 'B12', 'B13', 'B29'])  # Total RStoic heat duty = B11 + B12 + B13 + B29 #kW
    Cooler_duty = - aspen.Tree.FindNode(r"\Data\Blocks\B2\Output\QCALC").Value  # Total cooler duty = - B2 #kW negative sign indicates heat is removed
    Heater_duty = aspen.Tree.FindNode(r"\Data\Blocks\B15\Output\QCALC").Value  # Total heater duty = B15 #kW
    Dryer_duty = aspen.Tree.FindNode(r"\Data\Blocks\B16\Output\QCALC").Value  # Total dryer duty = B16 #kW
    Reboiler_duty_C1 = aspen.Tree.FindNode(r"\Data\Blocks\B27\Output\REB_DUTY").Value  # Reboiler duty of RECYCLING column = B27 #kW
    Condenser_duty_C1 = - aspen.Tree.FindNode(r"\Data\Blocks\B27\Output\COND_DUTY").Value  # Condenser duty of RECYCLING column = - B27 #kW negative sign indicates heat is removed
    LTW_actual = aspen.Tree.FindNode(r"\Data\Streams\S8\Output\MASSFLMX\MIXED").Value / aspen.Tree.FindNode(r"\Data\Streams\S8\Output\MASSFLMX\CISOLID").Value  # Achieved liquid/solid ratio in S8 (DS-LS target is LTW)

    #close Aspen
    aspen.Close()

    return Water_consumption, Ethanol_consumption, Acid_consumption, Lignin_mass, Cellulose_mass, Sugar_mass, Lignin_frac, Cellulose_frac, Sugar_frac, Pump_electricity, Reactor_duty, Cooler_duty, Heater_duty, Dryer_duty, Reboiler_duty_C1, Condenser_duty_C1, Simulation_status, Distill_status_C1, DS_WL_status, DS_WP_status, DS_LS_status, Error_blocks, LTW_actual



