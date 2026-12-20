# Comparison: dead reckoning vs Drupt vs Optimize

Area A, seeds [0, 1, 2, 3, 4], hw noise, real sensor sampling. Horizontal RMSE of the ROV (m, mean ± std over seeds) and mean thruster power (W). Drupt: best IMU position × filter per condition.

| Method | lawnmower, calm | lawnmower, 0.1 m/s | lawnmower, 0.2 m/s | figure-8, calm | figure-8, 0.1 m/s | figure-8, 0.2 m/s |
|---|---|---|---|---|---|---|
| Dead reckoning (thrust + AHRS) | 1.77 ± 1.08 m · 4.6 W | 17.54 ± 1.74 m · 6.3 W | 33.67 ± 1.28 m · 9.9 W | 2.14 ± 0.61 m · 3.9 W | 21.54 ± 2.11 m · 5.3 W | 39.91 ± 3.89 m · 8.6 W |
| Drupt, 2 IMUs + 0.2 kg ballast (best config) | 0.57 ± 0.03 m · 6.9 W | 1.35 ± 0.18 m · 8.2 W | 2.78 ± 0.31 m · 11.0 W | 0.59 ± 0.03 m · 6.6 W | 1.52 ± 0.12 m · 7.1 W | 3.35 ± 0.07 m · 9.8 W |
| Drupt, 2 IMUs + 1.0 kg ballast (best config) | 0.35 ± 0.03 m · 27.3 W | 0.47 ± 0.02 m · 27.6 W | 0.81 ± 0.15 m · 27.1 W | 0.34 ± 0.02 m · 27.9 W | 0.47 ± 0.05 m · 27.4 W | 0.96 ± 0.14 m · 27.2 W |
| Optimize stage 1, IMU every 1 m (16) | 0.45 ± 0.12 m · 4.6 W | 0.20 ± 0.01 m · 6.3 W | 0.22 ± 0.01 m · 9.9 W | 0.42 ± 0.13 m · 3.9 W | 0.24 ± 0.03 m · 5.3 W | 0.23 ± 0.01 m · 8.6 W |
| Optimize stage 1, IMU every 2 m (9) | 1.34 ± 0.18 m · 4.6 W | 0.35 ± 0.03 m · 6.3 W | 0.36 ± 0.03 m · 9.9 W | 1.19 ± 0.25 m · 3.9 W | 0.41 ± 0.06 m · 5.3 W | 0.37 ± 0.04 m · 8.6 W |
| Optimize stage 2, IMU every 1 m (16) | 0.36 ± 0.13 m · 4.6 W | 0.19 ± 0.02 m · 6.3 W | 0.18 ± 0.01 m · 9.9 W | 0.32 ± 0.11 m · 3.9 W | 0.25 ± 0.05 m · 5.3 W | 0.18 ± 0.01 m · 8.6 W |
| Optimize stage 2, IMU every 2 m (9) | 1.21 ± 0.24 m · 4.6 W | 0.29 ± 0.02 m · 6.3 W | 0.28 ± 0.03 m · 9.9 W | 0.92 ± 0.24 m · 3.9 W | 0.36 ± 0.05 m · 5.3 W | 0.27 ± 0.03 m · 8.6 W |

Ratio Drupt (best config) / Optimize stage 2 (1 m):

| Ballast | lawnmower, calm | lawnmower, 0.1 m/s | lawnmower, 0.2 m/s | figure-8, calm | figure-8, 0.1 m/s | figure-8, 0.2 m/s |
|---|---|---|---|---|---|---|
| 0.2 kg | 1.6× | 7.0× | 15.3× | 1.8× | 6.1× | 18.9× |
| 1.0 kg | 1.0× | 2.4× | 4.4× | 1.1× | 1.9× | 5.4× |
