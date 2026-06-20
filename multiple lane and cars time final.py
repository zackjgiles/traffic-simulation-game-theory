# -*- coding: utf-8 -*-
"""
Created on Mon Jan 26 14:40:32 2026

@author: zackj
"""

#packages

import numpy as np 
import matplotlib.pyplot as plt 
import time
import bisect
#import if need to parellellise multiple simulations at once using multiple cpu
#cores and uncomment alternitive itterate variables function.
#from multiprocessing import Pool 

# ============================================================
# EXECUTION MODES — set MODE to one of the strings below
# ============================================================
#
#  'game_theory'           — sweeps the cooperation fraction from 0.0 to 1.0
#                            and measures average payoff for cooperators,
#                            defectors and society at each value. identifies
#                            the Nash equilibrium, social optimum, and Social
#                            Efficiency Deficit (SED).
#
#  'gipps_validation'     — runs the density sweep to produce the fundamental
#                            traffic diagram, then runs a single simulation to
#                            produce Figure 4.1 individual vehicle trajectories
#                            (2 cooperators + 2 defectors). this is the complete
#                            Gipps model validation section of the thesis.
#
#  'throughput'            — spawns a fixed number of cars (target_cars) and
#                            measures how long each takes to travel from their
#                            start junction to their finish junction. gives
#                            direct average journey time and flow rate.
#
#  'game_crit_density'     — runs the density sweep first to find the critical
#                            density, then runs the game theory sweep at that
#                            specific density to test if the prisoner's dilemma
#                            structure changes at maximum throughput conditions.
#
#  'density_transit'       — runs throughput mode at increasing car counts and
#                            measures transit time at each density. validates
#                            that the Gipps model produces the expected result
#                            of longer journeys at higher densities (Pearson r).
#
#  'density_gametheory'    — runs the game theory sweep at multiple spawn rates
#                            and measures whether the SED and defector advantage
#                            change as traffic density increases. this is the
#                            core thesis result on whether congestion affects
#                            the strength of the social dilemma.
#
#  'adaptive'              — enables strategy evolution. cars switch between
#                            cooperator and defector based on recent interaction
#                            history (hard braking, being cut off, free flow).
#                            sweeps across density levels to show how equilibrium
#                            cooperation fraction changes with congestion.
#
# ============================================================


MODE = 'game_theory'  

#Global parameters

#Road & Time
rl = 30000               #road length
sl = 120                 #speed limit/desired speed
st = 3600                #simulation time
tau = 1                  #tick rate
n_L = 2                  #num of lanes 

#Vehicle
a_avg = 1.8              #avg accel 
b_max = 3                #max breaking acceleration 
b_est = 3.5              #est breaking power of car ahead 
react = 0.75              #reaction time 
v_len = 5                #length of vehicle


#Traffic Flow
spawn_rate = 0.225        #rate of spawn of new cars
target_cars = 600        #fixed car count for throughput mode
crit_gap = 25            #critical gap 
speed_trans = 15         #steepness of speed transition curve
incentive_threshold = 0.5  #minimum speed advantage to change lane 

#Strategy
coop_fraction = 0.3      #percentage of cooperators (cars that do not move)
lane_change_reward = -0.2  #reward penalty for lane change

#Memory
memory_window = 10        #number of recent interactions to consider
neg_threshold = 0.6      #fraction negative interactions needed to switch C -> D
pos_threshold = 0.2     #fraction negative interactions below which D reverts to C
brake_threshold = 0.7    #speed ratio (v_next/v) below which a hard brake is recorded
passive_interval = 50    #timesteps of free flow before a positive interaction is added

#Spawning
start_bias = 0.4         #bias for starting at start of road  
finish_bias = 0.5        #bias for finishing at fininsh of road
car_counter = 0          #car count
junction_pos = list(range(0, rl+1, 3000))    #number of junctions 


#Sweep iteration lists 
coop_fractions   = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # game_theory full sweep
density_spawn_rates   = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3] # spawn rates for density sweep modes
car_count_points      = [50, 100, 200, 400, 600, 800, 1000, 1200, 1500]        # car counts for density_transit

rng = np.random.default_rng(123) #random generator




#Objects 

class Car:
    def __init__(self, x, v, lane, car_id, v_des, a_max, v_len, b_max, react, b_est, strategy, start_x, finish_x):
        #changeable params 
        self.x = x          # position
        self.v = v          # speed
        self.lane = lane       #lane number
        self.reward = float(0.0) #reward function
        self.memory = []
        self.interaction_count = 0
        self.starting_strat = strategy
        self.strategy_history = [strategy]
        self.passive_timer = 0
        
        #fixed params 
        self.car_id = car_id         #id of car
        self.v_des = v_des      # Desired speed (speed limit)
        self.a_max = a_max      # Max accel
        self.v_len = v_len      #length of car 
        self.b_max = b_max      #max breaking allowed
        self.react = react      #reaction time 
        self.b_est = b_est      #estimate of breaking of car ahead 
        self.start_x = start_x
        self.finish_x = finish_x
        
        #Lane changing strategy 
        self.strategy = strategy # cooperator (C) or defector (D)
        
        
        # clearance between cars 
        self.s_eff = self.v_len + 2     #total size of car with length and buffer
         
        #next state buffers
        self.x_next = x         #next disired distance 
        self.v_next = v         #next disired speed 

class Road:
    def __init__(self, L, n_L):
        #fixed params
        self.L = L          #length of road 
        self.n_L = n_L            #number of lanes on road
        
    
#Functions

    
#function for spawning cars in with gaussian speed and accel

def spawn_car(car_id, lane, sl, a_avg, rng, strategy, start, finish):
    #convert speed from km/h to m/s 
    sl = sl/3.6
    
    if strategy == 'C':
        
        # Gaussian speed assigning
        v_avg = sl * 0.95
        v_sd = sl * 0.1
        v_des = float(rng.normal(v_avg, v_sd)) # random gaussian speed
        
        # Gaussian accel assigning
        a_sd = a_avg * 0.2
        a = float(rng.normal(a_avg, a_sd)) # random gaussian acceleration
        
    else:
        # Gaussian speed assigning
        v_avg = sl * 0.95
        v_sd = sl * 0.1
        v_des = float(rng.normal(v_avg, v_sd)) # random gaussian speed
        
        # Gaussian accel assigning
        a_sd = a_avg * 0.2
        a = float(rng.normal(a_avg, a_sd)) # random gaussian acceleration
    
    
    #returning individual initial car variables
    return Car(
        car_id = car_id,
        x = float(start),
        v = 0.0,
        v_des = v_des,
        a_max = a,
        lane = lane,
        v_len = v_len,
        b_max = b_max,
        react = react,
        b_est = b_est,
        start_x = float(start),
        finish_x = float(finish),
        strategy = strategy
        
    )    

#Car Dynamics


# speed function for free flow 

def free_speed(car: Car, dt):
    #car accelerates max and achieves v desired
    v = car.v 
    v_des = car.v_des
    a = car.a_max
    return v + 2.5 * a * dt * (1 - (v / v_des)) * (0.025 + (v / v_des))**0.5 # gipps free flow speed

    
# speed function for traffic 

def safe_speed(fol: Car, lead: Car, dt):
    # car adusts speed to follow leader 
    
    # assign speed
    v = fol.v
    v_lead = lead.v
    
    # assign acceleration  
    b = fol.b_max
    b_hat = fol.b_est
    
    gap = (lead.x - lead.s_eff) - fol.x  # gap between leader and following car
    
    #prevent overlap of two cars
    if gap <= 0.0:
        return 0.0
       
    # gipps speed in traffic
    #inside of bracket of gipps eqn in traffic as could be <0 needs to be calculated seperatly 
    inside = (b * dt) ** 2 + b * (2.0 * gap - v * dt - (v_lead ** 2) / b_hat)
    
    if inside <= 0.0:
        return 0.0
    
    return b * dt + inside**0.5


#partially bound traffic speed
def opt_speed(v_free, v_safe, gap, crit_gap, speed_trans):
    #weighting equation of speed given gap between cars 
    #based off bando 1995
    #w = gap/(gap + crit_gap)
    w = 0.5 * (np.tanh((gap - crit_gap) / speed_trans) + 1.0)
    return w * v_free + (1 - w) * v_safe




#function for updatingf car speed and position
def step_car(cars_alive, dt, n_L):
    
    #grouping cars by lane
    lane_dict = {L:[] for L in range(n_L)}
    for c in cars_alive:
        lane_dict[c.lane].append(c)
        
    # process lanes individually    
    for L in range(n_L):
        lane_cars = lane_dict[L]
        
        #sorting cars by position in lane
        lane_cars.sort(key = lambda c: c.x, reverse = True)
        
        #loop over cars in order and compute speed for car
        for i, fol in enumerate(lane_cars):
            v_free = free_speed(fol, dt)
            
            if i == 0:
                #no leader (front car)
                v_next = min(v_free, fol.v_des)
            else:
                #all other cars at safe speed to leader
                lead = lane_cars[i-1]
                v_safe = safe_speed(fol, lead, dt)
                
                gap = (lead.x - lead.s_eff) - fol.x
                v_part = opt_speed(v_free, v_safe, gap, crit_gap, speed_trans)
                
                
                #then choose next speed 
                v_next = min(v_free, v_safe, v_part, fol.v_des)
            
            #prevent nan and inf values
            if not np.isfinite(v_next):
                v_next = 0.0
                
            #prevent negative speed    
            v_next = max(0.0, v_next)
            
            # detect hard braking event → negative interaction
            if fol.v > 1.0:   # only if actually moving
                if v_next < fol.v * brake_threshold:
                    fol.memory.append(-1)
                    fol.interaction_count += 1
            
            #convert speed update to implied acceleration 
            a_step = (v_next - fol.v)/dt
            
            #update position
            x_next = fol.x + fol.v * dt + 0.5 * a_step * dt * dt
            
            #store next speed
            fol.v_next = v_next
            fol.x_next = x_next 
    
    #apply updates to all cars
    for c in cars_alive:
        c.v = c.v_next
        c.x = c.x_next
        
        
   
#   
# Lane Changing Fucntions
#   
      
def find_leader(car, sorted_lane_cars):
    xs = [-c.x for c in sorted_lane_cars]
    idx = bisect.bisect_right(xs, -car.x)
    return sorted_lane_cars[idx - 1] if idx > 0 else None

def find_follower(car, sorted_lane_cars):
    xs = [-c.x for c in sorted_lane_cars]
    idx = bisect.bisect_left(xs, -car.x)
    return sorted_lane_cars[idx] if idx < len(sorted_lane_cars) else None


# check incentive threshold

def check_insentive(car, current_leader, target_leader, dt):
    #returns true if car would go faster in other lane 
    #adapts eqn 7 of Sueyoshi
    
    #speed in current lane
    if current_leader is None:
        v_current = min(free_speed(car, dt), car.v_des)
    else:
        v_safe_cur = safe_speed(car, current_leader, dt)
        v_current = min(free_speed(car, dt), v_safe_cur, car.v_des)
    
    #speed in target lane 
    if target_leader is None:
        v_target = min(free_speed(car, dt), car.v_des)
    else:
        v_safe_target = safe_speed(car, target_leader, dt)
        v_target = min(free_speed(car, dt), v_safe_target, car.v_des)
        
    return v_target > v_current + incentive_threshold
      

def check_safety(car, target_follower):
    if target_follower is None:
        return True

    gap_behind = car.x - target_follower.x - target_follower.s_eff

    if gap_behind <= 0:
        return False

    # Sueyoshi eq. 8 equivalent: gap >= follower speed × safety time
    safe_gap_needed = target_follower.v * 1.5  # 1.5 second headway

    return gap_behind >= safe_gap_needed

def change_lane(cars_alive, dt, n_L):
    #for each defector car check adjacent lanes 
    #if incentive and safety checks are met move car to lane 
    #cooperators are skipped
    
    cars_changed = set()
    
    #sorted lane dict
    lane_dict = {L: [] for L in range(n_L)}
    for c in cars_alive:
        lane_dict[c.lane].append(c)
    for L in range(n_L):
        lane_dict[L].sort(key = lambda c: c.x, reverse = True)
    
    #process for each car 
    for car in cars_alive:
        
        if car.strategy == 'C':
            continue
        
        #identify adjacent lanes
        neighbours = []
        if car.lane > 0:
            neighbours.append(car.lane - 1)
        if car.lane < n_L - 1:
            neighbours.append(car.lane + 1)
        
        for target_lane in neighbours:
            target_cars = lane_dict[target_lane]
            
            #find relevant car in current and target
            current_leader = find_leader(car, lane_dict[car.lane])
            target_leader = find_leader(car, target_cars)
            target_follower = find_follower(car, target_cars)
            
            #check criterea
            incentive_met = check_insentive(car, current_leader, target_leader, dt)
            
            safety_met = check_safety(car, target_follower)
            
            if incentive_met and safety_met:
                # record positive interaction for the car that changed
                car.memory.append(+1)
                car.interaction_count += 1
                
                # record negative interaction for the car that got cut off
                if target_follower is not None:
                    target_follower.memory.append(-1)
                    target_follower.interaction_count += 1
                
                # execute lane change
                lane_dict[car.lane].remove(car)
                car.lane = target_lane
                lane_dict[target_lane].append(car)
                lane_dict[target_lane].sort(key=lambda c: c.x, reverse=True)
                cars_changed.add(car.car_id)
                break
    return cars_changed
            
def start_finish(rng, start_bias, finish_bias):
    # weights: position 0 is heavily favoured as a start point
    # weight decreases with distance along road
    n_junc = len(junction_pos)
    
    #start wieghts
    i = np.arange(n_junc)
    w_start = np.exp(-start_bias * i)
    w_start = w_start / w_start.sum()
    
    # pick start
    start_idx = rng.choice(n_junc, p = w_start)
    start = float(junction_pos[start_idx])
    
    #finish weights 
    candidates = [j for j in junction_pos if j > start]
    if not candidates:
        return start, float(junction_pos[-1])
   
    # map candidates to indices to weight them toward the end
    c = np.array(candidates, dtype=float)
    # weight increases with position along road
    w_finish = np.exp(finish_bias * (c - c.min()) / max(1.0, (c.max() - c.min())))
    w_finish = w_finish / w_finish.sum()
    
    finish = float(rng.choice(c, p=w_finish))
        
    return start, finish
    
    
    
def reward_func(car, sl, dt, lane_change_reward, changed_lane = False  ):
    sl_ms = sl/3.6
    reward = car.v / sl_ms
    
    if reward > 1.0:
        reward = 1.0
    
    if changed_lane: 
        reward += lane_change_reward
        
    return reward


def analyse_velocity(v_traj, strat_traj, sl, times):
    sl_ms = sl /3.6
    t_half = len(times) // 2 
    
    coop_v = []
    defect_v = []
    for cid in v_traj:
        vs = [v for v in v_traj[cid][t_half:] if not np.isnan(v) and v > 0]
        if not vs:
            continue
        norm_v = np.mean(vs) / sl_ms
        if strat_traj[cid] == 'C':
            coop_v.append(norm_v)
        else: 
            defect_v.append(norm_v)
            
    return coop_v, defect_v, np.mean(coop_v) if coop_v else np.nan, np.mean(defect_v) if defect_v else np.nan
    
    


def update_strategy(car,rng):
    #memory update for car strategy
    
    if len(car.memory) < 2:
        return
    
    recent = car.memory[-memory_window:]
    neg_fraction = recent.count(-1) / len(recent)
    
    #cooperator becomes defector if too many negative interactions
    if car.strategy == 'C' and neg_fraction >= neg_threshold:
        car.strategy = 'D'
        car.strategy_history.append('D')
        
    elif car.strategy == 'D' and neg_fraction <= pos_threshold:
        car.strategy = 'C'
        car.strategy_history.append('C')

def run_single_sim(args):
    frac, seed, rl, sl, st, tau, n_L, a_avg, lane_change_reward, local_spawn_rate = args
    
    local_rng = np.random.default_rng(seed * 100 + int(frac * 1000) + int(local_spawn_rate * 10000))
    start = time.perf_counter()
    
    x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, cft, cars_all = run_car(
        rl, sl, st, tau, n_L, a_avg, local_rng, lane_change_reward, frac, 'game_theory',
        local_spawn_rate=local_spawn_rate
    )
    
    end = time.perf_counter()
    coop_rewards, defect_rewards, avg_coop, avg_defect = analyse_velocity(v_traj, strat_traj, sl, times)
    all_rewards = [r for r in coop_rewards + defect_rewards if not np.isnan(r)]
    avg_social = np.mean(all_rewards) if all_rewards else np.nan
    
    return avg_coop, avg_defect, avg_social, (end - start)

"""
#This itterate_variables fucntion makes use of multiple cores of cpu to parellellise simulations for more comuptaionally 
#intense simulations or for multiple simulations at once to spread load 
def itterate_variables(fractions_to_test, rl, sl, st, tau, n_L, a_avg, rng, MODE, plot_each=False, n_runs=1):
    avg_coop_list = []
    avg_defect_list = []
    avg_social_list = []
    
    for frac in fractions_to_test:
        print(f"Running simulation with fraction {frac}")
        
        coop_runs, defect_runs, social_runs = [], [], []

        args_list = [
            (frac, seed, rl, sl, st, tau, n_L, a_avg, lane_change_reward, spawn_rate)
            for seed in range(n_runs)
        ]
        
        with Pool(3) as pool:
            results = pool.map(run_single_sim, args_list)
        
        coop_runs   = [r[0] for r in results]
        defect_runs = [r[1] for r in results]
        social_runs = [r[2] for r in results]
        
        for seed, r in enumerate(results):
            print(f"    Run time (frac={frac}, seed={seed}): {r[3]:.2f}s")
        
        avg_coop = float(np.nanmean(coop_runs))
        avg_defect = float(np.nanmean(defect_runs))
        avg_social = float(np.nanmean(social_runs))
        
        avg_coop_list.append(avg_coop)
        avg_defect_list.append(avg_defect)
        avg_social_list.append(avg_social)
        
        print(f"  C({frac}) = {avg_coop:.3f}  (±{np.nanstd(coop_runs):.3f})")
        print(f"  D({1-frac:.1f}) = {avg_defect:.3f}  (±{np.nanstd(defect_runs):.3f})")
        print(f"  social = {avg_social:.3f}")
        
        if plot_each:
            plot_individual_cars(x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, n_L, n_plots=4)
            plot_reward_comparison(coop_rewards, defect_rewards, avg_coop, avg_defect)
            plot_results(x_traj, v_traj, lane_traj, strat_traj, times, n_L)
    
    return fractions_to_test, avg_coop_list, avg_defect_list, avg_social_list   
"""

def itterate_variables(fractions_to_test, rl, sl, st, tau, n_L, a_avg, rng, MODE, plot_each=False, n_runs=3):
    avg_coop_list = []
    avg_defect_list = []
    avg_social_list = []
    
    for frac in fractions_to_test:
        print(f"Running simulation with fraction {frac}")
        
        coop_runs, defect_runs, social_runs = [], [], []

        for seed in range(n_runs):
            local_rng = np.random.default_rng(seed * 100 + int(frac * 1000))
            
            x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, cft, cars_all = run_car(
                rl, sl, st, tau, n_L, a_avg, local_rng, lane_change_reward, frac, 'game_theory'
            )
            coop_rewards, defect_rewards, avg_coop, avg_defect = analyse_velocity(v_traj, strat_traj, sl, times)
            all_rewards = [r for r in coop_rewards + defect_rewards if not np.isnan(r)]
            avg_social = np.mean(all_rewards) if all_rewards else np.nan
            
            coop_runs.append(avg_coop)
            defect_runs.append(avg_defect)
            social_runs.append(avg_social)
        
        avg_coop = float(np.nanmean(coop_runs))
        avg_defect = float(np.nanmean(defect_runs))
        avg_social = float(np.nanmean(social_runs))
        
        avg_coop_list.append(avg_coop)
        avg_defect_list.append(avg_defect)
        avg_social_list.append(avg_social)
        
        print(f"  C({frac}) = {avg_coop:.3f}  (±{np.nanstd(coop_runs):.3f})")
        print(f"  D({1-frac:.1f}) = {avg_defect:.3f}  (±{np.nanstd(defect_runs):.3f})")
        print(f"  social = {avg_social:.3f}")
        
        if plot_each:
            plot_individual_cars(x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, n_L, n_plots=4)
            plot_reward_comparison(coop_rewards, defect_rewards, avg_coop, avg_defect)
            plot_results(x_traj, v_traj, lane_traj, strat_traj, times, n_L)
    
    return fractions_to_test, avg_coop_list, avg_defect_list, avg_social_list       
  
    
def measure_throughput(x_traj, v_traj, rl, n_L, times):
    # Validate trajectory lengths are consistent
    lengths = [len(v) for v in x_traj.values()]
    if len(set(lengths)) > 1:
        # Trim all to shortest length to recover gracefully
        min_len = min(lengths)
        x_traj = {k: v[:min_len] for k, v in x_traj.items()}
        v_traj = {k: v[:min_len] for k, v in v_traj.items()}
        print(f"  Warning: trajectory length mismatch detected, trimmed to {min_len}")
    
    t_start_idx = int(len(times) // 2)
    
    
    all_x = np.array(list(x_traj.values())) 
    all_v = np.array(list(v_traj.values()))
    
    steady_x = all_x[:, t_start_idx:]
    steady_v = all_v[:, t_start_idx:]
    
    valid_mask = ~np.isnan(steady_x)
    avg_cars = valid_mask.sum() / steady_x.shape[1]
    density = avg_cars / (rl * n_L)
    
    valid_v = steady_v[valid_mask & (steady_v > 0)]
    avg_v = float(np.mean(valid_v)) if len(valid_v) > 0 else 0.0
    flow = density * avg_v
    
    return flow, density, avg_v
    
def measure_global_transition(density_points, rl, sl, st, tau, n_L, a_avg, rng, coop_fraction, plot_each=False):
    """
    Run multiple simulations at different densities and measure throughput.
        Chowdhury et al. (2000) - Throughput measurement (J = ρ × v)
    """
    global spawn_rate
    
    densities = []
    avg_velocities = []
    flows = []
    variances = []
    
    for spawn in density_points:
        print(f"\n{'='*60}")
        print(f"Testing spawn_rate = {spawn:.2f}")
        print(f"{'='*60}")
        
        # Run simulation at this spawn rate
        x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, cft, cars_all = run_car(
            rl, sl, st, tau, n_L, a_avg, rng, lane_change_reward, coop_fraction, 'density_sweep', local_spawn_rate=spawn
        )
        
        # Measure throughput for this run
        flow, density, avg_v = measure_throughput(x_traj, v_traj, rl, n_L, times)
        
        # Calculate velocity variance
        all_velocities = []
        t_start_idx = int(len(times) // 2)
        for car_id, velocities in v_traj.items():
            steady_v = velocities[t_start_idx:]
            valid_v = [v for v in steady_v if not np.isnan(v) and v > 0]
            all_velocities.extend(valid_v)
        
        var_v = np.var(all_velocities) if all_velocities else 0.0
        
        # Store results
        densities.append(density)
        avg_velocities.append(avg_v)
        flows.append(flow)
        variances.append(var_v)
        
        print(f"  Density ρ = {density:.4f} cars/m/lane")
        print(f"  Avg velocity ⟨v⟩ = {avg_v:.2f} m/s")
        print(f"  Throughput J = {flow:.4f} cars/s/lane")
        print(f"  Variance σ²(v) = {var_v:.2f}")
    
        if plot_each:
            print(f"  Plotting spawn_rate={spawn:.3f}...")
            plot_individual_cars(x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, n_L, n_plots=4)
            plot_cars_alive(x_traj, times)
            plot_results(x_traj, v_traj, lane_traj, strat_traj, times, n_L)
            #plot_lane_occupancy(lane_traj, times, n_L)
            
    # Find critical density (maximum throughput = capacity)
    critical_idx = np.argmax(flows)
    
    print(f"\n{'='*60}")
    print("PHASE TRANSITION ANALYSIS")
    print(f"{'='*60}")
    print(f"Critical density: ρ_c = {densities[critical_idx]:.4f} cars/m/lane")
    print(f"Maximum throughput: J_max = {flows[critical_idx]:.4f} cars/s/lane")
    print(f"Critical velocity: ⟨v⟩_c = {avg_velocities[critical_idx]:.2f} m/s")
    print(f"{'='*60}\n")
    
    return densities, avg_velocities, flows, variances, critical_idx          

def density_vs_transit_time(spawn_rates, rl, sl, st, tau, n_L, a_avg, rng, coop_fraction, plot_each=False):
    global spawn_rate
    densities = []
    avg_transit_list = []
    avg_cars_list = []
    flows = []

    for rate in spawn_rates:
        print(f"spawn_rate = {rate:.3f}")
        spawn_rate = rate

        x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, _, _, transit_times, avg_transit = run_car(
            rl, sl, st, tau, n_L, a_avg, rng, lane_change_reward, coop_fraction, 'density_transit',local_spawn_rate=rate
        )
        flow, density, avg_v = measure_throughput(x_traj, v_traj, rl, n_L, times)
        avg_cars = density * rl * n_L

        densities.append(density)
        avg_transit_list.append(avg_transit)
        avg_cars_list.append(avg_cars)
        flows.append(flow)
        print(f"    ρ={density:.4f}  avg_cars={avg_cars:.0f}  avg_transit={avg_transit:.1f}s  flow={flow:.5f}")

        if plot_each:
            plot_individual_cars(x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, n_L, n_plots=4)
            plot_cars_alive(x_traj, times)

    return densities, avg_transit_list, flows, np.array(avg_cars_list)

def density_gametheory_sweep(spawn_rates, coop_fractions, rl, sl, st, tau, n_L, a_avg, rng, plot_each=False):
    global spawn_rate
    densities, sed_list, d_advantage_list = [], [], []

    for spawn in spawn_rates:
        print(f"\nspawn_rate = {spawn:.3f}")
        spawn_rate = spawn
        fracs, coop_p, defect_p, social_p = itterate_variables(
            coop_fractions, rl, sl, st, tau, n_L, a_avg, rng, 'game_theory'
        )
        density = spawn / (sl / 3.6)
        so_idx = int(np.argmax(social_p))
        sed   = social_p[so_idx] - social_p[0]
        d_adv = float(np.nanmean([d - c for d, c in zip(defect_p, coop_p)]))
        densities.append(density)
        sed_list.append(sed)
        d_advantage_list.append(d_adv)
        print(f"  ρ={density:.4f}  SED={sed:.3f}  D_adv={d_adv:.3f}")

        if plot_each:
            print(f"  Plotting spawn_rate={spawn:.3f}...")
            plot_payoff_curves(fracs, coop_p, defect_p, social_p)

    return densities, sed_list, d_advantage_list

#function for full simulation and return trajectories with time  
def run_car(rl, sl, st, tau, n_L, a_max, rng, lane_change_reward, coop_fraction, MODE, local_spawn_rate=None):
    global car_counter
    car_counter = 0
    
    effective_spawn = local_spawn_rate if local_spawn_rate is not None else spawn_rate
    
    #initialise 
    dt = tau
    T = st
    
    #road = Road(L=rl, n_L = n_L)
    
    #car lists
    cars_alive = []
    cars_all = []
    
    if MODE in ('throughput', 'density_transit'):
        spawn_times = {}
        exit_times = {}
    
    if MODE != 'throughput':
        spawn_new = {
            lane: rng.exponential(1/effective_spawn)
            for lane in range(n_L)
            }
        
    
    times = []
    coop_fraction_over_time = []
    
    #add alive cars into all cars list
    cars_all = list(cars_alive)
    
    #disctionaries to store postion and velocities of all cars 
    x_traj = {}
    v_traj = {}
    lane_traj = {}
    strat_traj = {}
    reward_traj = {} 
    
    t = 0.0
    
    #while loop to spawn new cars and track through system 
    while t <= T:
        times.append(t)
        
        if MODE == 'throughput':
            if len(cars_alive) < target_cars:
                lane = rng.integers(0, n_L)
                strategy = 'C' if rng.random() < coop_fraction else 'D'
                start, finish = start_finish(rng, start_bias, finish_bias)
        
                # reject spawn if another car is too close at that start in that lane
                blocked = any(
                    (c.lane == lane) and (abs(c.x - start) < c.s_eff)
                    for c in cars_alive
                )        
                if not blocked:
                    new_car = spawn_car(car_counter, lane, sl, a_avg, rng, strategy, start, finish)
        
                    cars_alive.append(new_car)
                    cars_all.append(new_car)
        
                    spawn_times[new_car.car_id] = t
                    car_counter += 1
        
                    pad_len = len(times)
                    x_traj[new_car.car_id]      = [np.nan] * (pad_len - 1) 
                    v_traj[new_car.car_id]      = [np.nan] * (pad_len - 1) 
                    lane_traj[new_car.car_id]   = [np.nan] * (pad_len - 1)
                    reward_traj[new_car.car_id] = [np.nan] * (pad_len - 1) 
                    strat_traj[new_car.car_id]  = new_car.strategy
                    
                    L = len(times)
                    x_traj[new_car.car_id]      = x_traj[new_car.car_id][:L]
                    v_traj[new_car.car_id]      = v_traj[new_car.car_id][:L]
                    lane_traj[new_car.car_id]   = lane_traj[new_car.car_id][:L]
                    reward_traj[new_car.car_id] = reward_traj[new_car.car_id][:L]
                            
                    
        #spawn new cars if appropriate
        else:
            for lane in range(n_L):
                if t >= 2 + spawn_new[lane]:
                    strategy = 'C' if rng.random() < coop_fraction else 'D'
                    start, finish = start_finish(rng, start_bias, finish_bias)
                    new_car = spawn_car(car_counter, lane, sl, a_avg, rng, strategy, start, finish)
                    car_counter += 1
                    
                    cars_alive.append(new_car)
                    cars_all.append(new_car)
                    
                    if MODE == 'density_transit':
                        spawn_times[new_car.car_id] = t
                    
                    pad_len = len(times)  # times already has the current t appended
                    x_traj[new_car.car_id]      = [np.nan] * (pad_len - 1) 
                    v_traj[new_car.car_id]      = [np.nan] * (pad_len - 1) 
                    lane_traj[new_car.car_id]   = [np.nan] * (pad_len - 1) 
                    reward_traj[new_car.car_id] = [np.nan] * (pad_len - 1) 
                    strat_traj[new_car.car_id]  = new_car.strategy
                    
                    L = len(times)
                    x_traj[new_car.car_id]      = x_traj[new_car.car_id][:L]
                    v_traj[new_car.car_id]      = v_traj[new_car.car_id][:L]
                    lane_traj[new_car.car_id]   = lane_traj[new_car.car_id][:L]
                    reward_traj[new_car.car_id] = reward_traj[new_car.car_id][:L]
                    
                    spawn_new[lane] += rng.exponential(1/effective_spawn)
                
               
        cars_changed = change_lane(cars_alive, dt, n_L)
        
        #progress cars with step function        
        step_car(cars_alive, dt, n_L)
        
        #checking for cars that changed lanes
        for c in cars_alive:
            changed = c.car_id in cars_changed
            reward = reward_func(c, sl, dt, lane_change_reward, changed_lane = changed)
            c.reward += reward
            if MODE == 'adaptive':
                c.passive_timer += 1 
                if c.passive_timer >= passive_interval:
                    if c.v > 0.75 * (sl/3.6):
                        c.memory.append(+1)
                        c.interaction_count += 1 
                    c.passive_timer = 0
                update_strategy(c, rng)
            
        # track cooperation fraction at this timestep
        if cars_alive:
            frac = sum(1 for c in cars_alive if c.strategy == 'C') / len(cars_alive)
        else:
            frac = 0.0
        coop_fraction_over_time.append(frac)
        
        #trackign alive cars in system        
        alive_map = {c.car_id: c for c in cars_alive}

        for cid in list(x_traj.keys()):
            if cid in alive_map:
                c = alive_map[cid]
                x_traj[cid].append(c.x)
                v_traj[cid].append(c.v)
                lane_traj[cid].append(c.lane)
                reward_traj[cid].append(c.reward)
                strat_traj[cid] = c.strategy
            else:
                x_traj[cid].append(np.nan)
                v_traj[cid].append(np.nan)
                lane_traj[cid].append(np.nan)
                reward_traj[cid].append(np.nan)
    
        # Record exit times for throughput mode
        if MODE in ('throughput', 'density_transit'):
            for c in cars_alive[:]:
                if c.x >= c.finish_x:
                    exit_times[c.car_id] = t
        
        #remove cars that have reached end
        cars_alive = [c for c in cars_alive if c.x < c.finish_x]
        
        t += dt 
        
    
    # Calculate transit times if throughput mode
    if MODE in ('throughput', 'density_transit'):
        transit_times = {}
        for cid in exit_times:
            if cid in spawn_times:
                transit_times[cid] = exit_times[cid] - spawn_times[cid]
        
        avg_transit_time = np.mean(list(transit_times.values())) if transit_times else 0.0
        
        print(f"\nAverage transit time: {avg_transit_time:.2f} seconds = {avg_transit_time/60:.2f} minutes")
    
  
    
        return x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, coop_fraction_over_time, cars_all, transit_times, avg_transit_time 
    else:
        return x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, coop_fraction_over_time, cars_all



def plot_fundamental_diagram(densities, avg_velocities, flows, variances, critical_idx):

    fig, axes = plt.subplots(3, 1, figsize=(8, 11), dpi=300)

    ax = axes[0]
    ax.plot(densities, flows, 'o-', color='#0072B2', linewidth=2, markersize=7)
    ax.scatter(densities[critical_idx], flows[critical_idx],
               s=180, color='crimson', marker='*', edgecolor='black',
               linewidth=1.5, zorder=5,
               label=f'Critical density ρ_c = {densities[critical_idx]:.3f} veh/m/lane')
    ax.axvline(densities[critical_idx], color='crimson', linestyle='--', alpha=0.4)
    ax.set_ylabel('Throughput J (vehicles s⁻¹ lane⁻¹)', fontsize=11)
    ax.set_title('(i) Fundamental Diagram — Throughput vs Density', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(labelbottom=False)

    ax = axes[1]
    ax.plot(densities, avg_velocities, 'o-', color='#009E73', linewidth=2, markersize=7)
    ax.scatter(densities[critical_idx], avg_velocities[critical_idx],
               s=180, color='crimson', marker='*', edgecolor='black',
               linewidth=1.5, zorder=5,
               label=f'⟨v⟩ at ρ_c = {avg_velocities[critical_idx]:.1f} m/s')
    ax.axvline(densities[critical_idx], color='crimson', linestyle='--', alpha=0.4)
    ax.set_ylabel('Mean Velocity ⟨v⟩ (m s⁻¹)', fontsize=11)
    ax.set_title('(ii) Velocity–Density Relationship', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(labelbottom=False)

    ax = axes[2]
    ax.plot(densities, variances, 'o-', color='#CC79A7', linewidth=2, markersize=7)
    ax.axvline(densities[critical_idx], color='crimson', linestyle='--', alpha=0.4,
               label=f'ρ_c = {densities[critical_idx]:.3f} veh/m/lane')
    ax.set_xlabel('Traffic Density ρ (vehicles m⁻¹ lane⁻¹)', fontsize=11)
    ax.set_ylabel('Velocity Variance σ²(v) (m s⁻¹)²', fontsize=11)
    ax.set_title('(iii) Velocity Variance — Phase Transition Indicator', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout(h_pad=1.5)
    plt.savefig('Figure_4_3_fundamental_diagram.tiff', dpi=300, bbox_inches='tight')
    plt.show()

def plot_figure_4_1(x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, n_L):
    """
    Figure 4.1 — picks 2 cooperators and 2 defectors explicitly.
    Call after any single_run or game_theory run.
    """
    times_arr = np.array(times)
    rng_plot = np.random.default_rng(42)

    # Separate by strategy, only cars with enough data
    coops   = [cid for cid in x_traj if strat_traj[cid] == 'C'
               and sum(1 for v in x_traj[cid] if not np.isnan(v)) > 50]
    defects = [cid for cid in x_traj if strat_traj[cid] == 'D'
               and sum(1 for v in x_traj[cid] if not np.isnan(v)) > 50]

    # Prefer defectors that actually changed lane
    lane_changers = [cid for cid in defects
                     if len(np.unique([l for l in lane_traj[cid]
                                       if not np.isnan(l)])) > 1
                     and np.diff([l for l in lane_traj[cid]
                                  if not np.isnan(l)]).astype(bool).sum() < 50]
    
    chosen_D = list(rng_plot.choice(lane_changers, size=min(2, len(lane_changers)),
                                     replace=False)) if lane_changers else defects[:2]
    chosen_C = list(rng_plot.choice(coops, size=min(2, len(coops)),
                                     replace=False)) if coops else []

    # Interleave: C, D, C, D
    chosen = []
    for c, d in zip(chosen_C, chosen_D):
        chosen.extend([c, d])
    if not chosen:
        print("Not enough cars to plot Figure 4.1")
        return

    fig, axes = plt.subplots(len(chosen), 3,
                             figsize=(14, 3.5 * len(chosen)), dpi=300)
    if len(chosen) == 1:
        axes = [axes]

    for row, cid in enumerate(chosen):
        ax_pos, ax_spd, ax_lane = axes[row]
        strat     = strat_traj[cid]
        linestyle = '--' if strat == 'C' else '-'
        x         = np.array(x_traj[cid],    dtype=float)
        v         = np.array(v_traj[cid],     dtype=float)
        lane      = np.array(lane_traj[cid],  dtype=float)
        valid     = ~np.isnan(x)
        t_valid   = times_arr[valid]
        x_valid   = x[valid]
        v_valid   = v[valid] * 3.6          # m/s → km/h
        lane_valid = lane[valid]

        # Position — single colour per strategy (lane shown in right panel)
        colour = '#377eb8' if strat == 'C' else '#e41a1c'
        ax_pos.plot(t_valid, x_valid,
                    color=colour, linewidth=1.5, linestyle=linestyle)
        ax_pos.set_ylabel('Position (m)', fontsize=9)
        ax_pos.set_title(f'Car {cid} — {"Cooperator (C)" if strat=="C" else "Defector (D)"}',
                         fontsize=10)
        ax_pos.grid(True, alpha=0.3)

        # Speed
        ax_spd.plot(t_valid, v_valid, color='black', linewidth=1.2, linestyle=linestyle)
        ax_spd.axhline(y=120 * 0.9, color='green',  linestyle=':', alpha=0.6, label='90% limit')
        ax_spd.axhline(y=120 * 0.5, color='orange', linestyle=':', alpha=0.6, label='50% limit')
        ax_spd.set_ylabel('Speed (km/h)', fontsize=9)
        ax_spd.set_ylim(0, 140)
        ax_spd.legend(fontsize=7, loc='lower right')
        ax_spd.grid(True, alpha=0.3)

        # Lane
        ax_lane.step(t_valid, lane_valid, color='black',
                     linewidth=1.5, linestyle=linestyle, where='post')
        ax_lane.set_ylabel('Lane', fontsize=9)
        ax_lane.set_yticks(range(n_L))
        ax_lane.set_ylim(-0.5, n_L - 0.5)
        ax_lane.grid(True, alpha=0.3)

        if row == len(chosen) - 1:
            ax_pos.set_xlabel('Time (s)', fontsize=9)
            ax_spd.set_xlabel('Time (s)', fontsize=9)
            ax_lane.set_xlabel('Time (s)', fontsize=9)

    fig.suptitle('Figure 4.1 — Individual Vehicle Trajectories\n'
                 'Dashed = Cooperator (C), Solid = Defector (D) | Colour = lane',
                 fontsize=12)
    plt.tight_layout()
    plt.savefig('Figure_4_1_individual_trajectories.tiff', dpi=300, bbox_inches='tight')
    plt.show()
    
def plot_results(x_traj, v_traj, lane_traj, strat_traj, times, n_L):
    
    # --- colour map: one distinct colour per lane ---
    lane_colours = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3']  # up to 4 lanes
    times_arr = np.array(times)

    # ── PLOT 1: Position trajectories coloured by lane ──────────────────
    fig, ax = plt.subplots(figsize=(40, 10), dpi=300)

    for cid in x_traj:
        x    = np.array(x_traj[cid],    dtype=float)
        lane = np.array(lane_traj[cid], dtype=float)
        linestyle = '--' if strat_traj[cid] == 'C' else '-'

        # find where the lane changes so we can split the line
        # each segment between lane changes gets its own colour
        split_points = np.where(np.diff(lane) != 0)[0] + 1
        segments = np.split(np.arange(len(times_arr)), split_points)

        for seg in segments:
            if len(seg) == 0:
                continue
            seg_lane = lane[seg[0]]
            if np.isnan(seg_lane):
                continue
            colour = lane_colours[int(seg_lane) % len(lane_colours)]
            ax.plot(times_arr[seg], x[seg],
                    color=colour, linewidth=0.8, alpha=0.7, linestyle = linestyle)

    # legend for lanes
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color=lane_colours[L], linewidth=2, label=f'Lane {L}')
        for L in range(n_L)
    ]
    legend_handles += [
        Line2D([0], [0], color='black', linewidth=2, linestyle='-',  label='Defector (D)'),
        Line2D([0], [0], color='black', linewidth=2, linestyle='--', label='Cooperator (C)'),
    ]
    ax.legend(handles=legend_handles, fontsize=10)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Position (m)", fontsize=12)
    ax.set_title("Car positions over time — colour shows current lane\n"
                 "(colour change mid-line = lane change event)", fontsize=13)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    #plt.show()


def plot_lane_occupancy(lane_traj, times, n_L):
    
    times_arr = np.array(times)
    lane_colours = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3']
    
    # count how many cars are in each lane at each timestep
    occupancy = np.zeros((n_L, len(times_arr)))
    
    for cid in lane_traj:
        lane = np.array(lane_traj[cid], dtype=float)
        for L in range(n_L):
            occupancy[L] += (lane == L).astype(float)  # 1 if in lane L, 0 otherwise
    
    # ── PLOT 1: Raw occupancy over time ─────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5), dpi=300)
    
    for L in range(n_L):
        ax.plot(times_arr, occupancy[L],
                color=lane_colours[L], linewidth=1.5, label=f'Lane {L}')
    
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Number of cars", fontsize=12)
    ax.set_title("Lane occupancy over time", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    #plt.show()

    # ── PLOT 2: Stacked area — shows total traffic and lane share ────────
    fig, ax = plt.subplots(figsize=(12, 5), dpi=300)
    
    ax.stackplot(times_arr,
                 [occupancy[L] for L in range(n_L)],
                 labels=[f'Lane {L}' for L in range(n_L)],
                 colors=[lane_colours[L] for L in range(n_L)],
                 alpha=0.7)
    
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Number of cars", fontsize=12)
    ax.set_title("Lane occupancy — stacked (shows total cars in system + lane share)", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    #plt.show()

    # ── PLOT 3: Lane share as percentage ─────────────────────────────────
    # most useful for seeing if lanes are balancing out
    fig, ax = plt.subplots(figsize=(12, 5), dpi=300)
    
    total = occupancy.sum(axis=0)
    total[total == 0] = 1  # avoid division by zero at t=0
    
    for L in range(n_L):
        share = (occupancy[L] / total) * 100
        ax.plot(times_arr, share,
                color=lane_colours[L], linewidth=1.5, label=f'Lane {L}')
    
    ax.axhline(y=100/n_L, color='black', linestyle='--',
               alpha=0.4, label=f'Perfect balance ({100/n_L:.0f}%)')
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Share of total cars (%)", fontsize=12)
    ax.set_title("Lane share over time — dashed line = perfect balance", fontsize=13)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    #plt.show()

def plot_individual_cars(x_traj, v_traj, lane_traj, strat_traj, reward_traj, 
                         times, n_L, n_plots=8, thesis_fig=False):
    
    times_arr = np.array(times)
    lane_colours = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3']
    rng_plot = np.random.default_rng(42)

    if thesis_fig:
        # Force 2 cooperators + 2 defectors, filter lane oscillators
        coops = [cid for cid in x_traj if strat_traj[cid] == 'C'
                 and sum(1 for v in x_traj[cid] if not np.isnan(v)) > 50]
        defects = [cid for cid in x_traj if strat_traj[cid] == 'D'
                   and sum(1 for v in x_traj[cid] if not np.isnan(v)) > 50]
        lane_changers = [cid for cid in defects
                         if len(np.unique([l for l in lane_traj[cid]
                                           if not np.isnan(l)])) > 1
                         and np.diff([l for l in lane_traj[cid]
                                      if not np.isnan(l)]).astype(bool).sum() < 50]
        chosen_D = list(rng_plot.choice(lane_changers, size=min(2, len(lane_changers)),
                                         replace=False)) if lane_changers else defects[:2]
        chosen_C = list(rng_plot.choice(coops, size=min(2, len(coops)),
                                         replace=False)) if coops else []
        chosen = []
        for c, d in zip(chosen_C, chosen_D):
            chosen.extend([c, d])
        if not chosen:
            print("Not enough cars to plot.")
            return
    else:
        # prefer lane changers, filter oscillators
        lane_changers = []
        non_changers  = []
        for cid in x_traj:
            lane = np.array(lane_traj[cid], dtype=float)
            lane_clean = lane[~np.isnan(lane)]
            if len(lane_clean) < 10:
                continue
            if (len(np.unique(lane_clean)) > 1 and
                    np.diff(lane_clean).astype(bool).sum() < 50):
                lane_changers.append(cid)
            else:
                non_changers.append(cid)
        chosen = []
        if len(lane_changers) >= n_plots:
            chosen = list(rng_plot.choice(lane_changers, size=n_plots, replace=False))
        else:
            chosen = lane_changers[:]
            remaining = n_plots - len(chosen)
            if remaining > 0 and non_changers:
                extra = min(remaining, len(non_changers))
                chosen += list(rng_plot.choice(non_changers, size=extra, replace=False))
        if not chosen:
            print("No cars with enough data to plot.")
            return
    
    # ── plot each chosen car — now 4 columns ────────────────────────────
    fig, axes = plt.subplots(len(chosen), 3,
                             figsize=(20, 3.5 * len(chosen)),   # wider for 4th panel
                             dpi=300)
    
    if len(chosen) == 1:
        axes = [axes]   # ensure axes is always a list of rows
    
    for row, cid in enumerate(chosen):
        ax_pos, ax_spd, ax_lane = axes[row]
        
        x      = np.array(x_traj[cid],      dtype=float)
        v      = np.array(v_traj[cid],       dtype=float)
        lane   = np.array(lane_traj[cid],    dtype=float)
        reward = np.array(reward_traj[cid],  dtype=float)
        strat  = strat_traj[cid]
        linestyle = '--' if strat == 'C' else '-'
        
        # mask nans so lines don't connect across absent periods
        valid = ~np.isnan(x)
        #t_reward      = times_arr[valid]
        x_valid      = x[valid]
        v_valid      = v[valid]
        lane_valid   = lane[valid]
        reward_valid_mask = ~np.isnan(reward)
        reward_valid = reward[reward_valid_mask]
        t_reward     = times_arr[:len(reward)][reward_valid_mask]
        
        # final cumulative score (last non-nan value)
        reward_clean = reward_valid  # already nan-free
        final_score  = reward_clean[-1] if len(reward_clean) > 0 else 0.0
        
        # convert v from m/s to km/h for readability
        v_kmh = v_valid * 3.6
        
        # ── LEFT: position over time, coloured by lane ───────────────
        split_points = np.where(np.diff(lane_valid) != 0)[0] + 1
        segments = np.split(np.arange(len(t_reward)), split_points)
        
        for seg in segments:
            if len(seg) == 0:
                continue
            seg_lane = lane_valid[seg[0]]
            colour = lane_colours[int(seg_lane) % len(lane_colours)]
            ax_pos.plot(t_reward[seg], x_valid[seg],
                        color=colour, linewidth=1.5, linestyle=linestyle)
        
        ax_pos.set_ylabel("Position (m)", fontsize=9)
        ax_pos.set_title(f"Car {cid} (final: {strat})  |  Score: {final_score:.1f}", fontsize=10)
        ax_pos.grid(True, alpha=0.3)
        
        # ── MIDDLE: speed over time ───────────────────────────────────
        ax_spd.plot(t_reward, v_kmh, color='black', linewidth=1.2, linestyle=linestyle)
        ax_spd.axhline(y=120 * 0.9, color='green',  linestyle=':', alpha=0.6, label='90% limit')
        ax_spd.axhline(y=120 * 0.5, color='orange', linestyle=':', alpha=0.6, label='50% limit')
        ax_spd.set_ylabel("Speed (km/h)", fontsize=9)
        ax_spd.set_title(f"Car {cid} ({strat}) — Speed", fontsize=10)
        ax_spd.set_ylim(0, 160)
        ax_spd.legend(fontsize=7, loc='lower right')
        ax_spd.grid(True, alpha=0.3)
        
        # ── RIGHT: lane over time ─────────────────────────────────────
        ax_lane.step(t_reward, lane_valid, color='black',
                     linewidth=1.5, linestyle=linestyle, where='post')
        ax_lane.set_ylabel("Lane", fontsize=9)
        ax_lane.set_title(f"Car {cid} ({strat}) — Lane", fontsize=10)
        ax_lane.set_yticks(range(n_L))
        ax_lane.set_ylim(-0.5, n_L - 0.5)
        ax_lane.grid(True, alpha=0.3)
        
        # shared x label only on bottom row
        if row == len(chosen) - 1:
            ax_pos.set_xlabel("Time (s)", fontsize=9)
            ax_spd.set_xlabel("Time (s)", fontsize=9)
            ax_lane.set_xlabel("Time (s)", fontsize=9)
    
    fig.suptitle("Individual car trajectories — prioritising lane-changers\n"
                 "(colour = lane, linestyle: solid = D, dashed = C, score shown in title)",
                 fontsize=12)
    plt.tight_layout()
    #plt.show()

def plot_reward_comparison(coop_rewards, defect_rewards, avg_coop_reward, avg_defect_reward):
    """
    Create reward comparison plots showing distribution and mean comparison.
    
    Parameters:
        coop_rewards: list of final cumulative rewards for cooperators
        defect_rewards: list of final cumulative rewards for defectors
        avg_coop_reward: mean cooperator reward
        avg_defect_reward: mean defector reward
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    
    # Left: histogram of final rewards by strategy
    ax = axes[0]
    if coop_rewards:
        ax.hist(coop_rewards, bins=20, alpha=0.6, color='blue', label='Cooperators')
    if defect_rewards:
        ax.hist(defect_rewards, bins=20, alpha=0.6, color='red', label='Defectors')
    ax.axvline(avg_coop_reward, color='blue', linestyle='--', linewidth=2)
    ax.axvline(avg_defect_reward, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Cumulative Reward', fontsize=11)
    ax.set_ylabel('Number of Cars', fontsize=11)
    ax.set_title('Distribution of Final Rewards by Strategy', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Right: bar chart of mean rewards
    ax = axes[1]
    ax.bar(['Cooperator', 'Defector'], 
           [avg_coop_reward, avg_defect_reward],
           color=['blue', 'red'], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Average Normalised Velocity', fontsize=11)
    ax.set_title('Mean Reward Comparison', fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    #plt.show()


def plot_partial_bound_check(cars_alive_sample, dt, n_L, times_arr):
    """
    For a small sample of cars, plots v_free, v_safe and v_part side by side
    so you can verify the partial bound speed is behaving correctly.
    Run this DURING the simulation by passing cars_alive at a specific timestep.
    """
    
    # rebuild lane dict to find leaders
    lane_dict = {L: [] for L in range(n_L)}
    for c in cars_alive_sample:
        lane_dict[c.lane].append(c)
    for L in range(n_L):
        lane_dict[L].sort(key=lambda c: c.x, reverse=True)
    
    results = []   # store (car, v_free, v_safe, v_part, gap) tuples
    
    for L in range(n_L):
        lane_cars = lane_dict[L]
        for i, fol in enumerate(lane_cars):
            if i == 0:
                continue   # skip front car, no leader to follow
            
            lead = lane_cars[i - 1]
            gap = (lead.x - lead.s_eff) - fol.x
            
            if gap <= 0:
                continue   # skip overlapping cars
            
            v_free = free_speed(fol, dt)
            v_safe = safe_speed(fol, lead, dt)
            v_part = opt_speed(v_free, v_safe, gap, crit_gap, speed_trans)
            
            results.append((fol.car_id, v_free * 3.6, v_safe * 3.6, 
                            v_part * 3.6, gap, fol.strategy))
    
    if not results:
        print("No follower cars found to check.")
        return
    
    # ── Plot 1: scatter of gap vs all three speeds ───────────────────────
    # this is the most important check — v_part should form a smooth curve
    # sitting BETWEEN v_free and v_safe at every gap value
    gaps    = [r[4] for r in results]
    v_frees = [r[1] for r in results]
    v_safes = [r[2] for r in results]
    v_parts = [r[3] for r in results]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    
    ax = axes[0]
    ax.scatter(gaps, v_frees, s=8,  alpha=0.5, color='green',  label='v_free')
    ax.scatter(gaps, v_safes, s=8,  alpha=0.5, color='red',    label='v_safe')
    ax.scatter(gaps, v_parts, s=12, alpha=0.7, color='orange', label='v_part')
    
    # draw the theoretical weight curve for reference
    gap_range = np.linspace(0, max(gaps) * 1.1, 300)
    # v_part should trace between v_safe and v_free — show weight w vs gap
    w_curve = gap_range / (gap_range + crit_gap)
    ax.plot(gap_range, w_curve * 120, color='orange', linestyle='--', 
            linewidth=1.5, alpha=0.6, label=f'w×120 (shape check, crit_gap={crit_gap}m)')
    
    ax.axvline(x=crit_gap, color='black', linestyle=':', alpha=0.6, 
               label=f'crit_gap = {crit_gap}m (w=0.5 here)')
    ax.set_xlabel("Gap to leader (m)", fontsize=11)
    ax.set_ylabel("Speed (km/h)", fontsize=11)
    ax.set_title("Gap vs speed — v_part should sit between v_free and v_safe", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # ── Plot 2: histogram of which speed wins the min() ──────────────────
    # tells you how often each regime is actually active
    free_wins = 0
    safe_wins = 0
    part_wins = 0
    
    for _, vf, vs, vp, _, _ in results:
        winner = min(vf, vs, vp)
        if abs(winner - vs) < 0.01:
            safe_wins += 1
        elif abs(winner - vp) < 0.01:
            part_wins += 1
        else:
            free_wins += 1
    
    ax2 = axes[1]
    ax2.bar(['v_free wins', 'v_part wins', 'v_safe wins'],
            [free_wins, part_wins, safe_wins],
            color=['green', 'orange', 'red'], alpha=0.7, edgecolor='black')
    ax2.set_ylabel("Number of cars", fontsize=11)
    ax2.set_title("Which speed regime is active across all follower cars\n"
                  "(v_part should win at intermediate gaps)", fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')
    
    total = free_wins + part_wins + safe_wins
    for i, val in enumerate([free_wins, part_wins, safe_wins]):
        ax2.text(i, val + 0.5, f'{val}\n({100*val/total:.0f}%)', 
                ha='center', fontsize=10)
    
    plt.tight_layout()
    #plt.show()
    
    print(f"\nPartial bound check across {total} follower cars:")
    print(f"  v_free wins : {free_wins:4d} ({100*free_wins/total:.0f}%)")
    print(f"  v_part wins : {part_wins:4d} ({100*part_wins/total:.0f}%)")
    print(f"  v_safe wins : {safe_wins:4d} ({100*safe_wins/total:.0f}%)")
    print(f"\n  If v_part never wins, try reducing crit_gap (currently {crit_gap}m)")
    print("  If v_part always wins, try increasing crit_gap")
    
def plot_payoff_curves(fractions, coop_rewards, defect_rewards, social_rewards):
    """
    Plot payoff functions vs cooperation fraction (Sueyoshi et al. 2022, Figure 2).
    
    Identifies:
    - Nash equilibrium: φ where defectors dominate
    - Social optimum: φ that maximizes π_social
    - Social Efficiency Deficit: SED = π_social(opt) - π_social(Nash)
    
    Args:
        fractions: φ values tested
        coop_rewards: π_C(φ)
        defect_rewards: π_D(φ)
        social_rewards: π_social(φ)
    
    Returns:
        sed: Social Efficiency Deficit
        nash_idx: Index of Nash equilibrium
        so_idx: Index of social optimum
    """
    plt.figure(figsize=(10, 6), dpi=300)
    
    # Plot three curves (Sueyoshi et al. 2022, Figure 2 format)
    plt.plot(fractions, coop_rewards, 'o--', color='#0072B2',
         linewidth=2, markersize=8, label='Cooperator Payoff (πC)')
    plt.plot(fractions, defect_rewards, 's-', color='#D55E00',
         linewidth=2, markersize=8, label='Defector Payoff (πD)')
    plt.plot(fractions, social_rewards, '^-.', color='#009E73',
         linewidth=2, markersize=8, label='Social Payoff (πsocial)')
    
    # Mark Nash equilibrium (typically φ=0, all defectors)
    nash_idx = 0
    for i, (d, c) in enumerate(zip(defect_rewards, coop_rewards)):
        if d >= c:
            nash_idx = i
            break
        
    plt.scatter(fractions[nash_idx], social_rewards[nash_idx], 
               s=200, color='purple', marker='o', 
               edgecolor='black', linewidth=2, 
               label='Nash Equilibrium', zorder=5)
    
    # Mark social optimum (max social payoff)
    so_idx = np.argmax(social_rewards)
    plt.scatter(fractions[so_idx], social_rewards[so_idx], 
               s=200, color='gold', marker='*', 
               edgecolor='black', linewidth=2, 
               label='Social Optimum', zorder=5)
    
    plt.xlabel('Cooperation Fraction (φ)', fontsize=12)
    plt.ylabel('Average Normalised Velocity', fontsize=12)
    plt.title('Payoff Functions vs Cooperation Fraction', fontsize=13)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('GAME_THEORY_Payoff_functions.tiff', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Calculate Social Efficiency Deficit (Sueyoshi et al. 2022)
    sed = social_rewards[so_idx] - social_rewards[nash_idx]
    
    print(f"\n{'='*60}")
    print("GAME THEORY ANALYSIS RESULTS")
    print(f"{'='*60}")
    print(f"Nash Equilibrium: φ = {fractions[nash_idx]:.2f}, π = {social_rewards[nash_idx]:.2f}")
    print(f"Social Optimum:   φ = {fractions[so_idx]:.2f}, π = {social_rewards[so_idx]:.2f}")
    print(f"Social Efficiency Deficit (SED): {sed:.2f}")
    
    # Classify game type
    d_always_better = all(d >= c for d, c in zip(defect_rewards, coop_rewards))
    
    if d_always_better:
        if abs(sed) < 0.1:
            print("\nGame Classification: D-DOMINANT TRIVIAL GAME")
            print("  → Defection is both individually and socially optimal")
        else:
            print("\nGame Classification: D-DOMINANT PRISONER'S DILEMMA")
            print("  → Defectors always outperform cooperators")
            print("  → But Nash equilibrium is socially suboptimal (SED = {sed:.2f})")
    else:
        print("\nGame Classification: MIXED STRATEGY GAME")
        print("  → Payoff curves cross - optimal strategy depends on φ")
    
    print(f"{'='*60}\n")
    
    return sed, nash_idx, so_idx 

def plot_cooperation_evolution(times, coop_fraction_over_time, initial_fraction,
                                cft_list=None, spawn_rates=None):
    
    # if no sweep data, just plot single run
    if cft_list is None or spawn_rates is None:
        fig, ax = plt.subplots(figsize=(12, 5), dpi=300)
        ax.plot(times, coop_fraction_over_time, color='steelblue', linewidth=1.5)
        ax.axhline(y=initial_fraction, color='grey', linestyle='--',
                   alpha=0.7, label=f'Starting fraction ({initial_fraction:.0%})')
        eq_start = int(len(coop_fraction_over_time) * 0.8)
        eq_value = np.mean(coop_fraction_over_time[eq_start:])
        ax.axhline(y=eq_value, color='red', linestyle='--',
                   alpha=0.7, label=f'Equilibrium ≈ {eq_value:.2%}')
        ax.set_xlabel('Time (s)', fontsize=12)
        ax.set_ylabel('Cooperation Fraction', fontsize=12)
        ax.set_title('Evolution of Cooperation Fraction Over Time', fontsize=13)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return

    # subplot for each spawn rate
    n_plots = len(spawn_rates)
    fig, axes = plt.subplots(n_plots, 1, figsize=(12, 3.5 * n_plots), dpi=300, sharex=True)
    
    if n_plots == 1:
        axes = [axes]
    
    colours = plt.cm.viridis(np.linspace(0, 1, n_plots))
    
    for i, (ax, cft, spawn) in enumerate(zip(axes, cft_list, spawn_rates)):
        eq_start = int(len(cft) * 0.8)
        eq_value = np.mean(cft[eq_start:])
        
        ax.plot(times, cft, color=colours[i], linewidth=1.5)
        ax.axhline(y=initial_fraction, color='grey', linestyle='--',
                   alpha=0.7, label=f'Start ({initial_fraction:.0%})')
        ax.axhline(y=eq_value, color='red', linestyle='--',
                   alpha=0.7, label=f'Equilibrium ≈ {eq_value:.2%}')
        ax.set_ylabel('Coop Fraction', fontsize=9)
        ax.set_title(f'spawn_rate = {spawn:.2f}', fontsize=10)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.3)
    
    axes[-1].set_xlabel('Time (s)', fontsize=12)
    fig.suptitle('Cooperation Fraction Evolution by Spawn Rate', fontsize=13)
    plt.tight_layout()


def plot_density_vs_cooperation(density_list, eq_coop_list):
    """
    Show correlation between traffic density and equilibrium cooperation.
    Run at multiple spawn rates to generate data points.
    """
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    
    ax.plot(density_list, eq_coop_list, 'o-', color='steelblue',
            linewidth=2, markersize=9)
    
    ax.set_xlabel('Traffic Density ρ (cars/m/lane)', fontsize=12)
    ax.set_ylabel('Equilibrium Cooperation Fraction', fontsize=12)
    ax.set_title('Density vs Equilibrium Cooperation\n'
                 '(does congestion breed defection?)', fontsize=13)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # print correlation
    corr = np.corrcoef(density_list, eq_coop_list)[0, 1]
    print(f"Pearson correlation (density vs cooperation): {corr:.3f}")
    print("  (-1 = denser → less cooperation, 0 = no relationship, +1 = denser → more)")

def plot_adaptive_results(times, cft_list, spawn_rates, density_list,
                           eq_coop_list, strategy_switches_list,
                           total_interactions_list, avg_memory_list,
                           cars_with_no_memory_list, cars_total_list):

    times_arr = np.array(times)
    CB = ['#000000', '#E69F00', '#56B4E9', '#009E73', '#CC79A7', '#0072B2']
    LS = ['-', '--', '-.', ':', (0,(3,1,1,1)), (0,(5,1))]
    MK = ['o', 's', '^', 'D', 'v', 'P']

    # ── Figure 1: Cooperation fraction over time ──────────────────────────
    # One line per spawn rate, distinct colour + line style (readable in greyscale)
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    for i, (cft, spawn) in enumerate(zip(cft_list, spawn_rates)):
        eq = np.mean(cft[int(len(cft) * 0.8):])
        ax.plot(times_arr, cft,
                color=CB[i], linestyle=LS[i], linewidth=1.8,
                marker=MK[i], markevery=600, markersize=6,
                label=f'λ={spawn:.2f} veh/s/lane   φ_eq={eq:.0%}')
    ax.axhline(y=coop_fraction, color='grey', linestyle=':', linewidth=1.5,
               label=f'Initial fraction ({coop_fraction:.0%})')
    ax.set_xlabel('Time (s)', fontsize=11)
    ax.set_ylabel('Cooperation Fraction φ', fontsize=11)
    ax.set_title('Cooperation Fraction Evolution Under Adaptive Strategy Revision', fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig('Figure_4_8a_cooperation_evolution.tiff', dpi=300, bbox_inches='tight')
    plt.show()

    # ── Figure 2: Density vs equilibrium cooperation ──────────────────────
    # This is the primary result — tests the hypothesis directly
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    ax.plot(density_list, eq_coop_list,
            'o-', color='#0072B2', linewidth=2, markersize=9,
            markerfacecolor='white', markeredgewidth=2)
    for d, eq, s in zip(density_list, eq_coop_list, spawn_rates):
        ax.annotate(f'λ={s:.2f}', xy=(d, eq), xytext=(5, 5),
                    textcoords='offset points', fontsize=9)
    ax.axhline(y=coop_fraction, color='grey', linestyle=':', linewidth=1.5,
               label=f'Initial fraction ({coop_fraction:.0%})')
    ax.axhline(y=0.1, color='crimson', linestyle='--', linewidth=1.5,
               label='Nash equilibrium (φ_NE = 0.1, §4.2)')
    r = np.corrcoef(density_list, eq_coop_list)[0, 1]
    ax.text(0.97, 0.97, f'Pearson r = {r:.3f}',
            transform=ax.transAxes, ha='right', va='top', fontsize=11,
            bbox=dict(boxstyle='round', facecolor='lightyellow',
                      edgecolor='#aaaaaa', alpha=0.9))
    ax.set_xlabel('Traffic Density ρ (vehicles m⁻¹ lane⁻¹)', fontsize=11)
    ax.set_ylabel('Equilibrium Cooperation Fraction φ_eq', fontsize=11)
    ax.set_title('Equilibrium Cooperation Fraction vs Traffic Density', fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig('Figure_4_8b_density_equilibrium.tiff', dpi=300, bbox_inches='tight')
    plt.show()

    # ── Figure 3: Mechanism diagnostics ──────────────────────────────────
    # Left: switching % vs zero-memory % — shows mechanism was active
    # Right: mean memory length vs density — shows why higher density drives more switching
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    switch_pct = [100 * sw / tot if tot > 0 else 0
                  for sw, tot in zip(strategy_switches_list, cars_total_list)]
    no_mem_pct = [100 * nm / tot if tot > 0 else 0
                  for nm, tot in zip(cars_with_no_memory_list, cars_total_list)]
    x = np.arange(len(spawn_rates))
    w = 0.38
    b1 = ax1.bar(x - w/2, switch_pct, w, color='#0072B2',
                 edgecolor='black', linewidth=0.8, label='Switched strategy')
    b2 = ax1.bar(x + w/2, no_mem_pct, w, color='#E69F00',
                 edgecolor='black', linewidth=0.8, label='Zero-memory vehicles')
    for bar, n in zip(b1, strategy_switches_list):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'n={n}', ha='center', fontsize=8)
    for bar, p in zip(b2, no_mem_pct):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{p:.0f}%', ha='center', fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'{s:.2f}' for s in spawn_rates])
    ax1.set_xlabel('Spawn Rate λ (vehicles s⁻¹ lane⁻¹)', fontsize=11)
    ax1.set_ylabel('% of All Vehicles', fontsize=11)
    ax1.set_title('Strategy Switching and Zero-Memory Vehicle Proportions', fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

    ax2.plot(density_list, avg_memory_list,
             'o-', color='#0072B2', linewidth=2, markersize=8,
             markerfacecolor='white', markeredgewidth=2)
    ax2.set_xlabel('Traffic Density ρ (vehicles m⁻¹ lane⁻¹)', fontsize=11)
    ax2.set_ylabel('Mean Recorded Interactions per Vehicle', fontsize=11)
    ax2.set_title('Mean Memory Length vs Density', fontsize=11)
    ax2.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig('Figure_4_8c_mechanism_diagnostics.tiff', dpi=300, bbox_inches='tight')
    plt.show()


def plot_cars_alive(x_traj, times):
    times_arr = np.array(times)
    cars_alive_count = []
    
    for t_idx in range(len(times)):
        alive = sum(1 for traj in x_traj.values() if not np.isnan(traj[t_idx]))
        cars_alive_count.append(alive)
    
    fig, ax = plt.subplots(figsize=(12, 5), dpi=300)
    ax.plot(times_arr, cars_alive_count, color='steelblue', linewidth=1.5)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Number of cars alive')
    ax.set_title('Cars alive over time')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()   
 
def plot_density_transit(avg_cars, avg_transit_times, flows):
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    ax.plot(avg_cars, avg_transit_times, 'o-', color='steelblue', linewidth=2, markersize=8)
    ax.set_xlabel('Average Cars Alive', fontsize=11)
    ax.set_ylabel('Average Transit Time (s)', fontsize=11)
    ax.set_title('Traffic Load vs Transit Time', fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.savefig('GIPPS_VALIDATION_transit_time_vs_density.tiff', dpi=300, bbox_inches='tight')
    plt.tight_layout()
    if len(avg_cars) > 1:
        corr = np.corrcoef(avg_cars, avg_transit_times)[0, 1]
        print(f"Pearson r (avg cars vs transit time): {corr:.3f}  — expected close to +1")
 
def plot_density_gametheory(densities, sed_list, d_advantages):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    axes[0].plot(densities, sed_list, 'o-', color='red', linewidth=2, markersize=8)
    axes[0].axhline(y=0, color='black', linestyle='--', alpha=0.4)
    axes[0].set_xlabel('Density ρ (cars/m/lane)', fontsize=11)
    axes[0].set_ylabel('Social Efficiency Deficit (SED)', fontsize=11)
    axes[0].set_title('Does Congestion Strengthen the Dilemma?', fontsize=11)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(densities, d_advantages, 'o-', color='steelblue', linewidth=2, markersize=8)
    axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.4, label='D = C payoff')
    axes[1].set_xlabel('Density ρ (cars/m/lane)', fontsize=11)
    axes[1].set_ylabel('Mean Defector Advantage (D − C)', fontsize=11)
    axes[1].set_title('Defector Advantage vs Density', fontsize=11)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.savefig('gametheorydensity.tiff', dpi=300, bbox_inches='tight')
    plt.tight_layout()

    if len(densities) > 1:
        corr = np.corrcoef(densities, sed_list)[0, 1]
        print(f"Pearson r (density vs SED): {corr:.3f}")
        print("  (+1 = denser traffic → stronger dilemma, supports thesis argument)")
 
def standard_plots(x_traj, v_traj, lane_traj, strat_traj, reward_traj,
                    times, coop_rewards, defect_rewards, avg_coop, avg_defect, n_L):
    plot_results(x_traj, v_traj, lane_traj, strat_traj, times, n_L)
    plot_lane_occupancy(lane_traj, times, n_L)
    plot_individual_cars(x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, n_L, n_plots=8)
    plot_reward_comparison(coop_rewards, defect_rewards, avg_coop, avg_defect)
    plot_cars_alive(x_traj, times)
    print(f"Average cooperator reward: {avg_coop:.3f}")
    print(f"Average defector reward:   {avg_defect:.3f}")
 
def plot_normalised_rewards(reward_traj, strat_traj, x_traj):
    """
    Compares reward/journey_length to control for route bias.
    """
    norm_coop, norm_defect = [], []
    
    for cid in reward_traj:
        rewards = [r for r in reward_traj[cid] if not np.isnan(r)]
        positions = [x for x in x_traj[cid] if not np.isnan(x)]
        
        if len(rewards) < 2 or len(positions) < 2:
            continue
        
        journey_length = positions[-1] - positions[0]
        if journey_length <= 0:
            continue
        
        final_reward = rewards[-1]
        normalised = final_reward / journey_length
        
        if strat_traj[cid] == 'C':
            norm_coop.append(normalised)
        else:
            norm_defect.append(normalised)
    
    avg_nc = np.mean(norm_coop) if norm_coop else 0
    avg_nd = np.mean(norm_defect) if norm_defect else 0
    
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.bar(['Cooperator', 'Defector'], [avg_nc, avg_nd],
           color=['blue', 'red'], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Reward per metre travelled', fontsize=11)
    ax.set_title('Route-length normalised reward comparison\n'
                 '(controls for defectors taking longer routes)', fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    print("\n--- Test 7: Route-length normalised rewards ---")
    print(f"Cooperator reward/m:  {avg_nc:.6f}")
    print(f"Defector reward/m:    {avg_nd:.6f}")
    print(f"D advantage (raw):    {avg_nd - avg_nc:.6f}")
    if avg_nd > avg_nc:
        print("Defectors still outperform even when controlling for route length")
    else:
        print("WARNING: Raw defector advantage was route-length artefact")

if __name__ == "__main__":
    
    start_time = time.time()

    if MODE == 'game_theory':
        print("Running game theory analysis (cooperation fraction sweep)\n")
        
        fractions, coop_payoffs, defect_payoffs, social_payoffs = itterate_variables(
            coop_fractions, rl, sl, st, tau, n_L, a_avg, rng, 'game_theory'
        )

        sed, nash_idx, so_idx = plot_payoff_curves(
            fractions, coop_payoffs, defect_payoffs, social_payoffs
        )

        x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, cft, cars_all = run_car(
            rl, sl, st, tau, n_L, a_avg, rng, lane_change_reward, coop_fraction, 'game_theory'
        )
    
    
    if MODE == 'gipps_validation':
        print("Running Gipps model validation — fundamental diagram + individual trajectories\n")
        
        # Part 1: density sweep
        densities, avg_velocities, flows, variances, critical_idx = measure_global_transition(
            density_spawn_rates, rl, sl, st, tau, n_L, a_avg, rng, coop_fraction=0.3
        )
        plot_fundamental_diagram(densities, avg_velocities, flows, variances, critical_idx)
        
        # Part 2: short single run 
        _st_fig = 2000
        _spawn_fig = 0.15
        x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, cft, cars_all = run_car(
            rl, sl, _st_fig, tau, n_L, a_avg, rng, lane_change_reward,
            coop_fraction, 'single_run', local_spawn_rate=_spawn_fig
        )
        plot_individual_cars(x_traj, v_traj, lane_traj, strat_traj, reward_traj,
                             times, n_L, n_plots=4, thesis_fig=True)
    
    
    if MODE == 'throughput':
        x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, cft, cars_all, transit_times, avg_transit = run_car(
            rl, sl, st, tau, n_L, a_avg, rng, lane_change_reward, coop_fraction, 'throughput'
        )
        flow, density, avg_v = measure_throughput(x_traj, v_traj, rl, n_L, times)
        coop_rewards, defect_rewards, avg_coop_rewards, avg_defect_rewards = analyse_velocity(v_traj, strat_traj, sl, times)
        
        print(f"\n{'='*60}")
        print(f"THROUGHPUT ANALYSIS FOR {target_cars} CARS")
        print(f"{'='*60}")
        print(f"Density: {density:.4f} cars/m/lane")
        print(f"Average velocity: {avg_v:.2f} m/s ({avg_v*3.6:.2f} km/h)")
        print(f"Throughput: {flow:.4f} cars/s/lane = {flow*3600:.2f} cars/hour/lane")
        print(f"Average transit time: {avg_transit:.2f} seconds = {avg_transit/60:.2f} minutes")
        print(f"{'='*60}\n")
        
        standard_plots(x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, coop_rewards, defect_rewards, avg_coop_rewards, avg_defect_rewards, n_L)
    
        
    if MODE == 'density_transit':
        print("Running density vs transit time analysis — Gipps (1981)\n")
        d_vals, t_vals, f_vals, n_vals = density_vs_transit_time(
            density_spawn_rates, rl, sl, st, tau, n_L, a_avg, rng, coop_fraction
        )
        plot_density_transit(n_vals, t_vals, f_vals)
        
        x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, cft, cars_all,_,_ = run_car(
            rl, sl, st, tau, n_L, a_avg, rng, lane_change_reward, coop_fraction, 'density_transit'
        )
        plot_individual_cars(x_traj, v_traj, lane_traj, strat_traj, reward_traj, times, n_L, n_plots=4)
    
        corr = np.corrcoef(n_vals, t_vals)[0, 1]
        print(f"\nPearson r (avg cars vs transit time): {corr:.3f}")
        print(f"{'PASS' if corr > 0.8 else 'WEAK'}")
    
    if MODE == 'density_gametheory':
        print("Running density vs game theory sweep — Sueyoshi et al. (2022)\n")
        
        d_vals, sed_vals, adv_vals = density_gametheory_sweep(
            density_spawn_rates, coop_fractions, rl, sl, st, tau, n_L, a_avg, rng
        )
        plot_density_gametheory(d_vals, sed_vals, adv_vals)
        
        corr_sed = np.corrcoef(d_vals, sed_vals)[0, 1]
        corr_adv = np.corrcoef(d_vals, adv_vals)[0, 1]
        
        print("\n--- Test 6: Congestion breeds defection ---")
        print(f"Pearson r (density vs SED):              {corr_sed:.3f}")
        print(f"Pearson r (density vs defector advantage): {corr_adv:.3f}")
        print("\nInterpretation:")
        if abs(corr_sed) > 0.6:
            print(f"  STRONG RESULT — significant density-dilemma relationship, r={corr_sed:.3f}")
            if corr_sed < 0:
                print("  Negative r: high density SUPPRESSES the dilemma (congestion eliminates defection opportunity)")
            else:
                print("  Positive r: high density STRENGTHENS the dilemma")
    
    if MODE == 'adaptive':
        print("Running adaptive strategy simulation")
        print("Starting cooperation fraction:", coop_fraction)
    
        density_list            = []
        eq_coop_list            = []
        cft_list                = []
        strategy_switches_list  = []
        total_interactions_list = []
        avg_memory_list         = []
        cars_with_no_memory_list= []
        cars_total_list         = []
        times_ref               = None   # keep times from last run for x-axis
    
        for i, test_spawn in enumerate(density_spawn_rates):
            print(f"\n{'='*50}")
            print(f"spawn_rate = {test_spawn:.3f}  ({i+1}/{len(density_spawn_rates)})")
            print(f"{'='*50}")
            local_rng = np.random.default_rng(123 + i)
    
            x_t, v_t, lane_t, strat_t, reward_t, tms, cft, cars_all_sweep = run_car(
                rl, sl, st, tau, n_L, a_avg, local_rng, lane_change_reward,
                coop_fraction, MODE='adaptive', local_spawn_rate=test_spawn
            )
    
            flow, density, avg_v = measure_throughput(x_t, v_t, rl, n_L, tms)
            eq_coop = np.mean(cft[int(len(cft) * 0.8):])
    
            total_interactions  = sum(c.interaction_count for c in cars_all_sweep)
            strategy_switches   = sum(1 for c in cars_all_sweep if c.strategy != c.starting_strat)
            avg_memory_len      = np.mean([len(c.memory) for c in cars_all_sweep]) if cars_all_sweep else 0
            cars_with_no_memory = sum(1 for c in cars_all_sweep if len(c.memory) == 0)
    
            cft_list.append(cft)
            density_list.append(density)
            eq_coop_list.append(eq_coop)
            strategy_switches_list.append(strategy_switches)
            total_interactions_list.append(total_interactions)
            avg_memory_list.append(avg_memory_len)
            cars_with_no_memory_list.append(cars_with_no_memory)
            cars_total_list.append(len(cars_all_sweep))
            times_ref = tms
    
            print(f"  density={density:.4f}  eq_coop={eq_coop:.2%}")
            print(f"  Total interactions: {total_interactions}")
            print(f"  Strategy switches:  {strategy_switches} / {len(cars_all_sweep)}")
            print(f"  Avg memory length:  {avg_memory_len:.2f}")
            print(f"  Zero-memory cars:   {cars_with_no_memory} / {len(cars_all_sweep)}")
    
        # ── Main adaptive dashboard ───────────────────────────────────────────
        plot_adaptive_results(
            times_ref, cft_list, density_spawn_rates, density_list, eq_coop_list,
            strategy_switches_list, total_interactions_list,
            avg_memory_list, cars_with_no_memory_list, cars_total_list
        )
    
        # ── Individual car plots from the final (highest density) run ────────
        plot_individual_cars(x_t, v_t, lane_t, strat_t, reward_t, tms, n_L, n_plots=4)
    
        if len(density_list) > 1:
            corr = np.corrcoef(density_list, eq_coop_list)[0, 1]
            print(f"\nPearson r (density vs equilibrium cooperation): {corr:.3f}")
            print("  (-1 = more traffic → less cooperation, +1 = more traffic → more cooperation)")  
                

    finish_time = time.time()
    print(f"time to run {(finish_time - start_time)/60:.2f} mins") 

