"""Compare bisection-control and nonlinear-solver approaches for a 12-node HPWH.

This script uses a two-node predictive model to estimate outlet temperature over
15-minute intervals and then optimizes the next control setpoint based on those
predictions.
Also runs over constant nominal and elevated setpoints

Inputs: Flow data for a given site, ambient temperature, mains temperature, and initial node temperatures.
Outputs: CSV files containing the simulation results for each site and method, as well as a timing metrics CSV file comparing the two methods.
"""

import os
import datetime as dt
import pandas as pd
import numpy as np

from ochre import Dwelling
from ochre.utils import default_input_path  # for using sample files
from ochre import HeatPumpWaterHeater


import os
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint, Bounds
import time

#Global Parameters 
TANK_VOLUME = 151 #40g
MONTH_MIN = 20160*2
DAY_MIN = 1440

# Define equipment and simulation parameters
SETPOINT_DEFAULT = 51.5  # in C #alternate b/w 60 and 49
DEADBAND_DEFAULT = 8.17  # in C

MAX_SETPOINT = 60
MIN_SETPOINT = 49  # minimum setpoint - 40.6, 44.5, and 49

BISECTION_TEMP = 49


def get_rolling_max(data, current_date, horizon = 2, backlog = 28):# needs to receive previous two weeks of flow data, data should contain previous flow
    day_minutes = 60 * 24
    is_weekend = current_date.weekday() >= 5

    hist = data.iloc[:day_minutes * backlog].copy()
    hist.columns = ["readTime", "Flow"]
    hist["readTime"] = pd.to_datetime(hist["readTime"])
    hist["minute_of_day"] = hist["readTime"].dt.hour * 60 + hist["readTime"].dt.minute
    hist["is_weekend"] = hist["readTime"].dt.weekday >= 5

    # Max flow per minute-of-day (do NOT divide by 60 if Flow is already L/min)
    profile = (
        hist[hist["is_weekend"] == is_weekend]
        .groupby("minute_of_day")["Flow"]
        .max()
    )

    start_mod = current_date.hour * 60 + current_date.minute
    predicted_flow = [
        float(profile.get((start_mod + i) % day_minutes, 0.0))
        for i in range(horizon * 60)
    ]
    return predicted_flow
    
def get_rolling_flow_avg(data, current_date, horizon=2, backlog=14):
    day_minutes = 60 * 24
    is_weekend = current_date.weekday() >= 5

    hist = data.iloc[:day_minutes * backlog].copy()
    hist.columns = ["readTime", "Flow"]
    hist["readTime"] = pd.to_datetime(hist["readTime"])
    hist["minute_of_day"] = hist["readTime"].dt.hour * 60 + hist["readTime"].dt.minute
    hist["is_weekend"] = hist["readTime"].dt.weekday >= 5

    # Mean flow per minute-of-day (no / 60 division)
    profile = (
        hist[hist["is_weekend"] == is_weekend]
        .groupby("minute_of_day")["Flow"]
        .mean()
    )

    start_mod = current_date.hour * 60 + current_date.minute
    predicted_flow = [
        float(profile.get((start_mod + i) % day_minutes, 0.0))
        for i in range(horizon * 60)
    ]

    return predicted_flow



#n node prediction simulation
def predict_two_node(setpoint, temp_states, temp_amb, temp_mains, draw, duration = 135, tank_volume = TANK_VOLUME, nodes=2, low_power = True, wetbulb = 15, ambient = 20, mains = 7):
    equipment_args = {
        "start_time": dt.datetime(2026, 1, 1, 0, 0), #10292, 90023,  # year, month, day, hour, minute
        "time_res": dt.timedelta(minutes=1),
        "duration": dt.timedelta(minutes = duration),
        "verbosity": 9,  # required to get setpoint and deadband in results
        "save_results": False,  # if True, must specify output_path
        # "output_path": os.getcwd(),        # Equipment parameters
        "Setpoint Temperature (C)": setpoint,
        "Tank Volume (L)": tank_volume,
        "Tank Height (m)": 1.22,
        "UA (W/K)": 2.17,
        "HPWH COP (-)": 4.5,
        "water_nodes": nodes,
        "Low Power HPWH":low_power
    }

    # Create water draw schedule
    times = pd.date_range(
        equipment_args["start_time"],
        equipment_args["start_time"] + equipment_args["duration"],
        freq=equipment_args["time_res"],
        inclusive="left",
    )
    #withdraw_rate = np.random.choice([0, water_draw_magnitude], p=[0.99, 0.01], size=len(times))
    withdraw_rate = draw
    withdraw_rate = withdraw_rate[:len(times)]

    schedule = pd.DataFrame(
        {
            "Water Heating (L/min)": withdraw_rate,
            "Water Heating Setpoint (C)": setpoint,  # Setting so that it can reset
            "Water Heating Deadband (C)": DEADBAND_DEFAULT,  # Setting so that it can reset
            "Zone Temperature (C)": temp_amb,
            "Zone Wet Bulb Temperature (C)": wetbulb,  # Required for HPWH
            "Mains Temperature (C)": temp_mains,
        },
        index=times,
    )

    # Initialize equipment
    hpwh = HeatPumpWaterHeater(schedule=schedule, **equipment_args)



    #Temp initialization
    temp_n1 = temp_states[2] #Node 3
    temp_n2 = temp_states[9] #Node 10
    if nodes == 1:
        hpwh.model.states[:] = np.array([(temp_n1 + temp_n2) / 2])
    elif nodes == 12:
        hpwh.model.states = temp_states
        #hpwh.model.states[:] = np.array([temp_n1, temp_n1, temp_n1, temp_n2, temp_n2, temp_n2, temp_n2, temp_n2, temp_n2, temp_n2, temp_n2, temp_n2])#temp_states
    else:
        hpwh.model.states[:] = np.array([temp_n1, temp_n2])

    # Simulate
    control_signal = {}
    setpoints = []

    try:
        for t in hpwh.sim_times:
            #maintain consistent setpoint for the duration of the simulation
            control_signal = {
                "Setpoint": setpoint
            }

            setpoints.append(setpoint)
            # Run with controls
            _ = hpwh.update(control_signal=control_signal)

        
        df = hpwh.finalize()

        if nodes == 1:
            cols_to_save = [
                        "T_WH1",
                        "Hot Water Outlet Temperature (C)",
             ]
            to_save = df.loc[:, cols_to_save]
            to_save = to_save[:-1]
        
            t_1 = to_save["T_WH1"].values[-1]
            t_2 = t_1  # For single-node simulation, both node temperatures are the same
        
        else:
            cols_to_save = [
                "Hot Water Outlet Temperature (C)",
                "T_WH1",
                "T_WH2"
            ]
            to_save = df.loc[:, cols_to_save]
            to_save = to_save[:-1]

            t_1 = to_save["T_WH1"].values[-1]   
            t_2 = to_save["T_WH2"].values[-1]
            if nodes == 12:                
                t_1 = df["T_WH3"].values[-1]
                t_2 = df["T_WH10"].values[-1]




        #return to_save
        return t_1, t_2, to_save["Hot Water Outlet Temperature (C)"].to_numpy()
    
    except Exception as e:
        # Return penalty value (110 C) for invalid configurations
        # This tells optimizer this setpoint is out of bounds
        print(f"Warning: Simulation failed: for setpoint {setpoint}{str(e)}")
        return temp_n1, temp_n2, np.full(15, 0.0)



import numpy as np
from scipy.optimize import minimize, Bounds




def bisection_control(temp_states, setpoint_initial, ambient, mains, draw, horizon = 2, sim_nodes=2, n_iter = 5, low_power = False): #performs 5 bisection control iterations
    min_temp = MIN_SETPOINT
    max_temp = MAX_SETPOINT

    #Moving upper and lower bounds for viable setpoints
    upper_bound = max_temp
    lower_bound = min_temp

    setpoint = setpoint_initial
    setpoint = 49
    draw_len = horizon * 60 #Expected draw values over minutes
    if len(draw) < (draw_len):
        draw = np.append(draw, [0] * (draw_len - len(draw))) #if insufficient draw value, fill rest with zeroes
    #Compare to just selecting max setpoint by default unless there is no predicted draw
    if sum(draw[0:60]) >= 2000: #If we expect more than N Liters of draw, default to 60C
        return 60
    else:            
        for iteration in range(n_iter):            
            t1, t2, t_out = predict_two_node(setpoint, temp_states, ambient, mains, draw, nodes = sim_nodes, duration = draw_len,  low_power = low_power) #returns outlet temperature
            if (t_out < BISECTION_TEMP).any(): #If any output temperatures fall below 49C, increase setpoint      
                lower_bound = setpoint #setpoint must be above current setpoint
                setpoint = setpoint + (upper_bound - setpoint)/2 #move halfway to upper bound
                if setpoint > max_temp - 0.5:
                    setpoint = max_temp
                    return t_out, setpoint
            else: #setpoint is viable
                #return 49
                if setpoint == MIN_SETPOINT:    
                    return t_out, setpoint
                upper_bound = setpoint
                setpoint = setpoint - (setpoint - lower_bound)/2
                if setpoint < min_temp + 0.5: #if setpoint is too close to min_temp, return min_temp
                    setpoint = min_temp
            
        return t_out, upper_bound    


#Methods : bisection, nonlinear, load_shift, setpoint
def simulate_12_node(site_number, method = "bisection", setpoint_default = SETPOINT_DEFAULT, tank_volume = TANK_VOLUME, draw = "rolling", horizon = 2, backlog = 14, mpc_freq = 15, sim_nodes = 2, bisection_iter = 5, low_power = True, wetbulb = 15, ambient = 20, mains = 7):
    df = pd.read_csv(f"ochre\\defaults\\Input Files\\Ecotope_flow\\net_flow_{site_number}.csv", header=None)
    first_line = df.iloc[backlog * DAY_MIN, 0] #get start_time from backlog into dataset
    start_time = dt.datetime.strptime(first_line.split(",")[0], "%Y-%m-%d %H:%M:%S") #parse start_time from first line of csv
    #start_time = dt.datetime.strptime(first_line.split(",")[0], "%m/%d/%Y %H:%M") #parse start_time from first line of csv
    
    simulation_days = len(df) // (24 * 60)  - 30 # Calculate the number of days based on the number of rows in the CSV file    
    #simulation_days = 80 #for testing purposes, lower to 100 days
    

    equipment_args = {
        "start_time": start_time,  # year, month, day, hour, minute
        "time_res": dt.timedelta(minutes=1),
        "duration": dt.timedelta(days=simulation_days),
        "verbosity": 9,  # required to get setpoint and deadband in results
        "save_results": False,  # if True, must specify output_path
        # "output_path": os.getcwd(),        # Equipment parameters
        "Setpoint Temperature (C)": setpoint_default,
        "Tank Volume (L)": tank_volume,
        "Tank Height (m)": 1.22,
        "UA (W/K)": 2.17,
        "HPWH COP (-)": 4.5,
        "water_nodes": 12,
        "Low Power HPWH": low_power,
    }

    # Create water draw schedule
    times = pd.date_range(
        equipment_args["start_time"],
        equipment_args["start_time"] + equipment_args["duration"],
        freq=equipment_args["time_res"],
        inclusive="left",
    )

    withdraw_rate = df.iloc[:, 1].to_numpy()  # Assuming the second column contains the flow data
    previous_rate = df.copy() #back up of last two weeks, holds rolling average

    history_deficit_threshold = 1 #1 hour of previous history tracked
    withdraw_rate = withdraw_rate[backlog * DAY_MIN:backlog * DAY_MIN + len(times)] #stagger by backlog
    
    perfect_draws = withdraw_rate.copy()


    schedule = pd.DataFrame(
        {
            "Water Heating (L/min)": withdraw_rate,
            "Water Heating Setpoint (C)": setpoint_default,  # Setting so that it can reset
            "Water Heating Deadband (C)": DEADBAND_DEFAULT,  # Setting so that it can reset
            "Zone Temperature (C)": ambient,
            "Zone Wet Bulb Temperature (C)": wetbulb,  # Required for HPWH
            "Mains Temperature (C)": mains,
        },
        index=times,
    )

    # Initialize equipment
    hpwh = HeatPumpWaterHeater(schedule=schedule, **equipment_args)

    #CHANGE THIS LATER< DEBUGGING FOR COLD DRAW   
    #hpwh.model.states[:] = np.array([mains, mains, mains, mains, mains, mains, mains, mains, mains, mains, mains, mains]) #initialize all nodes to mains temperature

    # Simulate
    control_signal = {}
    setpoints = []
    predicted_temps = [] 
    predicted_draws = []

    setpoint = setpoint_default     
    #generate noise for setpoint profile

    # ==================== LOGGING SETUP ====================
    # log_file_path = f"timestep_log_site_{site_number}_{method}_{draw}.csv"
    # log_file = open(log_file_path, "w")
    # # Write header with requested metrics
    # log_file.write("Timestamp,Hot Water Unmet Demand (kWh),Energy (kWh)\n")
    # =======================================================

    draw_len = horizon * 60 #PREDICITON HORIZON 
    predicted_temps = [] #predicted temperatures
    for t in hpwh.sim_times:
        # Change setpoint based on hour of day
        #get optimal setpoint
        if method == "load_shifting": #load up from 5 - 6 am, peak hours 5 - 9 pm, load up from 4 to 5
            if (0 <= t.hour <= 6) or t.hour >= 21: #Less use expected
                setpoint = 49
            else:
                setpoint = 60
        
        #Change setpoint every 15 minutes        
        if (t.minute % mpc_freq == 0):

            if method != 'load_shifting' and method != 'constant':
                #Every 15 minutes, get predicted draw for next 2 hours, solve for dynamic setpoint
                if draw == "rolling":
                    predict_draws = get_rolling_flow_avg(previous_rate, t, horizon = horizon, backlog = backlog)
                elif draw == "max":                    
                    predict_draws = get_rolling_max(previous_rate, t, horizon = horizon, backlog = backlog)
                elif draw == "perfect": #every 15 minutes, we extract the first 15 elements  
                    predict_draws = perfect_draws[0:draw_len] #gets two hour horizon
                    # then remove 15 values
                    perfect_draws = perfect_draws[mpc_freq:]                

                if method == "bisection" or method == "rbc":                    
                    t_out, setpoint = bisection_control(hpwh.model.next_states, setpoint, ambient, mains, predict_draws, sim_nodes=sim_nodes, horizon = horizon, n_iter = bisection_iter, low_power = low_power) #get node temperatures from 3 and 10
                    predicted_temps.append(t_out)
                    predicted_draws.append(predict_draws)

                    previous_rate = previous_rate[mpc_freq:]#[60 * mpc_freq:] #shuffle previous rate by mpc_freq minutes


            
        control_signal = {
            "Setpoint": setpoint
        }

        setpoints.append(setpoint)

        # Run with controls
        _ = hpwh.update(control_signal=control_signal)

        # Run with controls        


        
    df = hpwh.finalize()


    #Compute kWh
    df["Hot Water Unmet Demand (kWh)"] = df['Hot Water Unmet Demand (kW)'] / 60
    df['Water Heating Electric Energy (kWh)'] = df['Water Heating Electric Power (kW)']/ 60  # energy per minute

    cols_to_save = [
        "Hot Water Outlet Temperature (C)",
        "Hot Water Unmet Demand (kWh)",
        'Water Heating Electric Power (kW)',
        "Water Heating Electric Energy (kWh)",
        "Water Heating Heat Pump COP (-)",
        "Water Heating Mode",
        "T_WH1",
        "T_WH3",
        "T_WH6" ,       
        "T_WH10",
        "T_WH12"
    ]

    to_save = df.loc[:, cols_to_save]
    to_save['Setpoints'] = setpoints
    to_save["Draw Data"] = pd.Series(withdraw_rate, index=to_save.index)

    to_save



    to_save = to_save[1:-1] 
    #Flatten predicted_temps array
    predicted_draws = [x for sublist in predicted_draws for x in sublist]
    draws_df = pd.DataFrame(predicted_draws, columns=["Predicted Draw (L/min)"])
    draws_df.to_csv(f'predicted_draws_site_{site_number}_{method}_{draw}_{sim_nodes}_120V_{horizon}_{backlog}_{mpc_freq}.csv', header=True, index=False)
    predicted_temps = [x for sublist in predicted_temps for x in sublist]
    temps_df = pd.DataFrame(predicted_temps, columns=["Predicted Outlet Temperature (C)"])
    temps_df.to_csv(f'predicted_temps_site_{site_number}_{method}_{draw}_{sim_nodes}_120V_{horizon}_{backlog}_{mpc_freq}.csv', header=True, index=False)
    if method == 'constant':
        if low_power:
            to_save.to_csv(f'output_site_{site_number}_{tank_volume}(L)_{setpoint}_120V.csv', header=True, index=False)    
        else:
            to_save.to_csv(f'output_site_{site_number}_{tank_volume}(L)_{setpoint}_240V.csv', header=True, index=False)    
    else:
        if low_power:
            to_save.to_csv(f'output_site_{site_number}_{method}_{draw}_{sim_nodes}_120V_{horizon}_{backlog}_{mpc_freq}.csv', header=True, index=False)
        else:
            to_save.to_csv(f'output_site_{site_number}_{method}_{draw}_{sim_nodes}_240V.csv', header=True, index=False)



# ================================
# SITES
# ================================ 22096


import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import os

# Get the absolute path of the script file
script_path = os.path.abspath(__file__)
# Get the directory containing the script
# 
script_dir = os.path.dirname(script_path)

# Change to that directory
os.chdir(script_dir)

site_number = 10441

simulate_12_node(site_number, method = "bisection", draw="rolling", sim_nodes=2, low_power = True, horizon = 3, backlog = 14, mpc_freq = 15)
simulate_12_node(site_number, method = "bisection", draw="max", sim_nodes=2, low_power = True, horizon = 3, backlog = 14, mpc_freq = 15)
        

