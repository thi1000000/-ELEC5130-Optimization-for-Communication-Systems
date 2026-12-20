# Batch (offline smoothing) vs causal (real-time)

Horizontal RMSE [m], mean ± std over seeds. Causal Optimize: re-solved every 1 s (stage 2) or at every 0.2 s frame (stage 1) on the window ending now, DR (+ estimated current) in between. Causal Drupt: trailing average.

| Method | Mode | lawnmower, calm | lawnmower, 0.1 m/s | lawnmower, 0.2 m/s | figure-8, calm | figure-8, 0.1 m/s | figure-8, 0.2 m/s |
|---|---|---|---|---|---|---|---|
| Drupt 0.2 kg (best config) | batch | 0.57 ± 0.04 | 1.33 ± 0.20 | 2.80 ± 0.32 | 0.58 ± 0.02 | 1.55 ± 0.17 | 3.38 ± 0.19 |
| Drupt 0.2 kg (best config) | causal | 0.63 ± 0.04 | 1.39 ± 0.19 | 2.85 ± 0.28 | 0.64 ± 0.02 | 1.57 ± 0.17 | 3.54 ± 0.22 |
|  |  | | | | | | |
| Drupt 1.0 kg (best config) | batch | 0.33 ± 0.04 | 0.42 ± 0.07 | 0.84 ± 0.20 | 0.32 ± 0.04 | 0.42 ± 0.07 | 0.99 ± 0.19 |
| Drupt 1.0 kg (best config) | causal | 0.38 ± 0.04 | 0.47 ± 0.07 | 0.87 ± 0.19 | 0.37 ± 0.03 | 0.47 ± 0.06 | 1.02 ± 0.19 |
|  |  | | | | | | |
| Optimize stage 1, IMU every 1 m | batch | 0.47 ± 0.12 | 0.21 ± 0.03 | 0.22 ± 0.03 | 0.43 ± 0.10 | 0.24 ± 0.03 | 0.22 ± 0.04 |
| Optimize stage 1, IMU every 1 m | causal | 0.48 ± 0.11 | 0.25 ± 0.04 | 0.35 ± 0.06 | 0.44 ± 0.10 | 0.28 ± 0.05 | 0.35 ± 0.05 |
|  |  | | | | | | |
| Optimize stage 1, IMU every 2 m | batch | 1.37 ± 0.19 | 0.35 ± 0.04 | 0.37 ± 0.03 | 1.19 ± 0.22 | 0.42 ± 0.04 | 0.39 ± 0.03 |
| Optimize stage 1, IMU every 2 m | causal | 1.38 ± 0.18 | 0.43 ± 0.07 | 0.57 ± 0.12 | 1.20 ± 0.22 | 0.49 ± 0.07 | 0.59 ± 0.10 |
|  |  | | | | | | |
| Optimize stage 2, IMU every 1 m | batch | 0.36 ± 0.13 | 0.20 ± 0.03 | 0.18 ± 0.04 | 0.34 ± 0.09 | 0.25 ± 0.04 | 0.18 ± 0.04 |
| Optimize stage 2, IMU every 1 m | causal | 0.39 ± 0.13 | 0.23 ± 0.04 | 0.23 ± 0.04 | 0.36 ± 0.09 | 0.28 ± 0.04 | 0.22 ± 0.04 |
|  |  | | | | | | |
| Optimize stage 2, IMU every 2 m | batch | 1.22 ± 0.23 | 0.31 ± 0.04 | 0.30 ± 0.05 | 0.93 ± 0.20 | 0.37 ± 0.04 | 0.29 ± 0.05 |
| Optimize stage 2, IMU every 2 m | causal | 1.31 ± 0.23 | 0.35 ± 0.05 | 0.36 ± 0.05 | 1.04 ± 0.20 | 0.41 ± 0.05 | 0.35 ± 0.04 |
|  |  | | | | | | |

Mean wall time per run (one Monte-Carlo draw, whole mission) [s]:
- Optimize stage 1, IMU every 1 m / batch: 0.9
- Optimize stage 1, IMU every 1 m / causal: 25.9
- Optimize stage 1, IMU every 2 m / batch: 0.5
- Optimize stage 1, IMU every 2 m / causal: 16.0
- Optimize stage 2, IMU every 1 m / batch: 24.0
- Optimize stage 2, IMU every 1 m / causal: 165.6
- Optimize stage 2, IMU every 2 m / batch: 2.2
- Optimize stage 2, IMU every 2 m / causal: 42.3
