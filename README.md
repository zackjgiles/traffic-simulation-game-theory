# traffic-simulation-game-theory
Agent-based traffic simulation modelling cooperate/defect driver strategies using game theory. Final-year BSc Physics thesis.

# Microscale Traffic Simulation with Game-Theoretic Lane Changing

A microscale (agent-based) traffic simulation built in Python to investigate how individual lane-changing decisions affect collective traffic flow on a dual carriageway. Each vehicle is an agent following a **prisoner's dilemma** framework — choosing between cooperating (holding lane) and defecting (changing lanes for individual speed gain) — layered on top of realistic car-following physics.

Final-year BSc Physics with Data Science thesis, TU Dublin (2026).

## What it does

The model embeds a game-theoretic strategy framework inside a physically validated traffic model:

- **Car-following physics:** the Gipps model (free-flow and safe-following speed regimes) with a tanh-blended partially-bound speed for smooth transitions between the two, giving a formal collision-free guarantee.
- **Lane changing:** the Sueyoshi et al. criterion — defectors change lanes when both an incentive condition (target lane faster by a threshold) and a safety condition (sufficient gap behind) are met; cooperators never change lane.
- **Agents:** each vehicle is spawned (Poisson process) with a strategy, a Gaussian-sampled desired speed, and physical parameters, then routed between junctions on a 30 km two-lane road.
- **Adaptive strategies:** in adaptive mode, vehicles carry a memory of recent interactions (hard braking, being cut off, smooth free-flow) and switch strategy based on it.

Five experimental modes drive the analysis: density–transit validation, fundamental-diagram density sweep, a cooperation-fraction sweep, a combined density–game-theory sweep, and the adaptive evolution mode.

## Key findings

- **Model validation:** transit time rose monotonically with density (Pearson r > 0.97), and the fundamental diagram reproduced the expected free-flow-to-congested phase transition, with velocity variance peaking near the transition — confirming the physics is realistic before any game theory is layered on.
- **A real social dilemma exists:** the system showed near-D-dominant prisoner's dilemma structure, with a Nash equilibrium at a cooperation fraction of 0.2 and a Social Efficiency Deficit of 0.188 — i.e. full cooperation would yield meaningfully better flow than self-interested behaviour produces.
- **Congestion's effect is non-linear:** the strength of the dilemma (SED) rose with density to a peak at intermediate density, then *fell* as both lanes saturated and the speed gap between lanes closed — defection only pays when there's a faster lane to jump to.
- **Congestion drives defection (adaptive mode):** equilibrium cooperation fell from 98% at low density to 18% at high density (r = -0.941), showing that congestion pushes a memory-based population toward defective behaviour through accumulated bad experiences — not just rational calculation.

## How to run

Requires Python 3, NumPy, and Matplotlib.

```bash
pip install numpy matplotlib
python main.py
```

*(Replace `main.py` with the actual entry-point filename.)* The simulation mode (`density_transit`, `density_sweep`, `game_theory`, `density_gametheory`, `adaptive`) and parameters such as road length, lane count, speed limit, spawn rate, and cooperation fraction are set at the top of the script. A fixed random seed is used for reproducibility.

## Built with

- Python 3
- NumPy (numerical operations, array handling)
- Matplotlib (visualisation)

## Notes

This was an independent research project: the model architecture, experimental design, and all scientific analysis and interpretation are my own. Generative AI tools assisted with debugging, plotting code, and document structuring, as disclosed in the thesis — no simulation data or conclusions were AI-generated.
