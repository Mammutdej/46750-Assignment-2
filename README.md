# 46750 - Assignment 2: An Energy Community as a Flexibility Provider

Starter package for **Group Assignment 2** of *46750 - Optimization in Modern Power Systems* (DTU).
It contains the input data of every question (in `data/`), the Assignment 1 data loader extended to a
community and the scenario-generation module of Question 3 (in `src/`).


## 1. Reproducing the report (group code)

Run every command from this folder after the setup of Section 1 (academic Gurobi licence needed for
Questions 2 and 3). Every output is written to `results/`.

| Report item | Command | Output in `results/` |
|---|---|---|
| Q1: reference model R, congestion check | `python run_q1_reference.py` | printed |
| Q1: base case R, I, C (cost, peak, exceedance, hourly imports) | `python run_q1.py` | printed |
| Q1: contract-terms sensitivity | `python run_q1_sensitivity.py` | `q1_sensitivity.csv/.png/.pdf` |
| Q2: pricing problem DP (cap only) | `python run_q2.py` | printed |
| Q2: indifferent member-hours | `python run_q2_indifference.py` | `q2_indifference.csv` |
| Q2: budget balance and IR steps, discount and cap sweeps, Figure 2 | `python run_q2_variants.py all` | `q2_steps_*.csv`, `q2_sweep_*`, `q2_benchmarks.csv` |
| Q3: generated scenarios (theta per member, draw indices, checks) | `python run_q3_scenarios.py` | `q3_scenarios_in_sample_seed1_N10.csv`, `q3_scenarios_out_of_sample_seed100_N100.csv` |
| Q3: validation table, every model at N = 1, theta = 1 (cap only, budget balance, CVaR, tail bound, CC) | `python run_q3.py --validate` | printed; `q3_prices_N1.csv` (deterministic DP prices) |
| Q3: deterministic baseline with budget balance and IR (3 stages of 300 s) | `python run_q3.py` | printed; `q3_prices_baseline_N1.csv` |
| Q3: validation of every variant (N = 1, theta = 1) | `python run_q3_risk.py --study validate --requirements none` | printed (372.16 for all) |
| Q3: SDP^E and SDP^CVaR at N = 5, beta sweep | `python run_q3_risk.py --study cvar --n 5 --requirements none --time-limit 900 --gap 0.001` | `q3_risk_cvar_N5_noreq.csv`, `q3_prices_*_N5_noreq.csv` |
| Q3: SDP^CC at N = 5, epsilon sweep (joint and individual) | `python run_q3_risk.py --study cc --n 5 --requirements none --time-limit 900 --skip-e --eps 0 0.2 0.4` | `q3_risk_cc_N5_noreq_rerun.csv` |
| Q3: SDP^E and SDP^CC at N = 10, epsilon sweep | `python run_q3_risk.py --study cc --n 10 --requirements none --time-limit 900 --gap 0.001` | `q3_risk_cc_N10_noreq.csv`, `q3_prices_*_N10_noreq.csv` |
| Q3: central dispatch C per scenario (perfect-information lower bound) | `python run_q3_central_check.py --n 5` | `q3_central_check_N5.csv` |
| Q3: out-of-sample evaluation of every saved price vector (incl. the deterministic N1) | `python run_q3_evaluation.py` | `q3_eval_<model>.csv` |
| Q3: figure deterministic vs stochastic vs central dispatch | `python run_q3_plot.py` | `q3_oos_comparison.pdf/.png` |
| Q3: model size as a function of N and the members | `python run_q3_size.py` | `q3_model_size.csv` |





