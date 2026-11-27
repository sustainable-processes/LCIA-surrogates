import win32com.client as win32
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import os
from math import floor
import time
from datetime import datetime

def Aspen_simulation(
        No_stage,       # no. of stages for distillation column
        S6_L,           # kg, stream_S6_L
        s_Cellulose_to_Storage1, # kg, stream_to_cellulose_storage
        Lig_dry_P,      # bar, pressure for drying
        Lig_dry_T_LB,   # C, dry T LB
        Lig_dry_T_UB,   # C, dry T UB
        Cell_dry_P,     # bar, pressure for drying
        Cell_dry_T_LB,  # C, dry T LB
        Cell_dry_T_UB   # C, dry T UB
):

    aspen = win32.Dispatch('Apwn.Document.39.0')

    script_directory = os.path.dirname(os.path.realpath(__file__))
    file_path = os.path.join(script_directory, 'BioSep_solvent_recovery.bkp')
    aspen.InitFromArchive2(file_path)

    aspen.Visible = False # Ture or False
    # Use raw strings (r"") or double backslashes (\\)
    aspen.Tree.FindNode(r"\Data\Blocks\DISTILL\Input\NSTAGE").Value = No_stage
    aspen.Tree.FindNode(r"\Data\Blocks\DISTILL\Input\FEED_STAGE\S6L").Value = int((No_stage + 1) / 2)  # get integer for the feed inlet
    aspen.Tree.FindNode("\Data\Blocks\DISTILL\Input\BASIS_D").Value = S6_L['Methanol']*0.99 # recycle sufficient methanol
    aspen.Tree.FindNode("\Data\Streams\LIG\Input\FLOW\CIPSD\LIGNIN").Value = S6_L['Lig']    # kg, Lignin

    aspen.Tree.FindNode("\Data\Streams\CELLWET\Input\FLOW\CIPSD\CELLULOS").Value = s_Cellulose_to_Storage1['Cell']
    aspen.Tree.FindNode("\Data\Streams\CELLWET\Input\FLOW\MIXED\METHANOL").Value = s_Cellulose_to_Storage1['Methanol']
    aspen.Tree.FindNode("\Data\Streams\CELLWET\Input\FLOW\MIXED\MIBK").Value = s_Cellulose_to_Storage1['MIBK']
    #aspen.Tree.FindNode("\Data\Streams\CELLWET\Input\FLOW\MIXED\WATER").Value = s_Cellulose_to_Storage1['Water']

    aspen.Tree.FindNode(r'\Data\Streams\S6L\Input\FLOW\MIXED\METHANOL').Value = S6_L['Methanol']
    aspen.Tree.FindNode(r'\Data\Streams\S6L\Input\FLOW\MIXED\MIBK').Value = S6_L['MIBK']
    aspen.Tree.FindNode(r'\Data\Streams\S6L\Input\FLOW\MIXED\WATER').Value = S6_L['Water']

    # to change
    aspen.Tree.FindNode(r"\Data\Blocks\EVAPORAT\Input\PRES").Value = Lig_dry_P # pressure for dryer
    aspen.Tree.FindNode(r"\Data\Flowsheeting Options\Design-Spec\DRY-LIG\Input\LOWER").Value = Lig_dry_T_LB # lower bound for dryer T
    aspen.Tree.FindNode(r"\Data\Flowsheeting Options\Design-Spec\DRY-LIG\Input\UPPER").Value = Lig_dry_T_UB # upper bound for dryer T

    aspen.Tree.FindNode(r"\Data\Blocks\DRYCELL\Input\PRES").Value = Cell_dry_P  # pressure for dryer
    aspen.Tree.FindNode(r"\Data\Flowsheeting Options\Design-Spec\DRY-CEL\Input\LOWER").Value = Cell_dry_T_LB  # lower bound for dryer T
    aspen.Tree.FindNode(r"\Data\Flowsheeting Options\Design-Spec\DRY-CEL\Input\UPPER").Value = Cell_dry_T_UB  # upper bound for dryer T

    # Run the simulation
    aspen.Engine.Run2()
    time.sleep(0.5) # Pause execution for 0.5 seconds

    Simulation_Convergency = aspen.Tree.FindNode(r"\Data\Results Summary\Run-Status\Output\CVSTAT").Value # 1 Doesn't Convergence; 0 Converge
    Simulation_error_message1 = aspen.Tree.FindNode(r"\Data\Results Summary\Run-Status\Output\PER_ERROR").Value # 1 Doesn't Convergence; 0 Converge
    Distill_error_message2 = aspen.Tree.FindNode(r"\Data\Blocks\DISTILL\Output\BLKSTAT").Value # 1 Doesn't Convergence; 0 Converge
    Simulation_error_message2 = aspen.Tree.FindNode(r"\Data\Results Summary\Run-Status\Output\UOSSTAT").Value # 1 Doesn't Convergence; 0 Converge

    Energy_heat_methanol = aspen.Tree.FindNode(r'\Data\Results Summary\Utility-Sum\Output\DUTY\DIST-H').Value # MJ,
    Energy_cool_methanol = aspen.Tree.FindNode(r'\Data\Results Summary\Utility-Sum\Output\DUTY\DIST-C').Value + aspen.Tree.FindNode(r'\Data\Results Summary\Utility-Sum\Output\DUTY\COOLER').Value  # MJ, cooling energy for distillation
    Energy_MIBK = aspen.Tree.FindNode(r'\Data\Results Summary\Utility-Sum\Output\DUTY\LIG-DRY').Value # MJ,
    Energy_dry_cellulose = aspen.Tree.FindNode(r'\Data\Results Summary\Utility-Sum\Output\DUTY\DRY-CELL').Value  # MJ,
    Re_Methanol = aspen.Tree.FindNode("\Data\Streams\METHANOL\Output\MASSFLOW\MIXED\METHANOL").Value + aspen.Tree.FindNode("\Data\Streams\MIBK\Output\MASSFLOW\MIXED\METHANOL").Value  # kg,
    Re_MIBK = aspen.Tree.FindNode(
        "\Data\Streams\METHANOL\Output\MASSFLOW\MIXED\MIBK").Value + aspen.Tree.FindNode(
        "\Data\Streams\MIBK\Output\MASSFLOW\MIXED\MIBK").Value  # kg,
    
     # Extract reflux ratio from DISTILL unit
    Reflux_ratio = aspen.Tree.FindNode(r"\Data\Blocks\DISTILL\Output\RR").Value  # reflux ratio

    #close Aspen
    aspen.Close()
    #aspen.Quit()

    return Energy_heat_methanol, Energy_cool_methanol, Energy_MIBK, Energy_dry_cellulose, Re_Methanol, Re_MIBK, Simulation_Convergency, Simulation_error_message1, Simulation_error_message2, Distill_error_message2, Reflux_ratio
