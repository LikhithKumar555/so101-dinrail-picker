# Gap study: ideal vs realistic simulation (detector perception)

| Profile | Placed | 95 % CI | vs ideal (points) | 95 % CI | perception | wrong block | grasp | place | perception xy (median) | place across (median abs) |
|---|---|---|---|---|---|---|---|---|---|---|
| `ideal` | 120/120 = 100.0 % | 100.0 - 100.0 | +0.0 | +0.0 .. +0.0 | 0 | 0 | 0 | 0 | 0.09 mm | 0.54 mm |
| `handeye` | 120/120 = 100.0 % | 100.0 - 100.0 | +0.0 | +0.0 .. +0.0 | 0 | 0 | 0 | 0 | 0.67 mm | 1.06 mm |
| `camera` | 120/120 = 100.0 % | 100.0 - 100.0 | +0.0 | +0.0 .. +0.0 | 0 | 0 | 0 | 0 | 0.08 mm | 0.57 mm |
| `camera_notone` | 120/120 = 100.0 % | 100.0 - 100.0 | +0.0 | +0.0 .. +0.0 | 0 | 0 | 0 | 0 | 0.07 mm | 0.55 mm |
| `joints_1deg` | 56/120 = 46.7 % | 34.2 - 59.2 | -53.3 | -65.8 .. -40.8 | 0 | 0 | 9 | 55 | 0.09 mm | 2.82 mm |
| `realistic` | 50/120 = 41.7 % | 30.0 - 53.3 | -58.3 | -70.0 .. -46.7 | 0 | 0 | 9 | 61 | 0.69 mm | 3.07 mm |
| `realistic_notone` | 51/120 = 42.5 % | 30.8 - 54.2 | -57.5 | -69.2 .. -45.8 | 0 | 0 | 9 | 60 | 0.68 mm | 3.06 mm |
| `joints_0.5deg` | 108/120 = 90.0 % | 81.7 - 96.7 | -10.0 | -18.3 .. -3.3 | 0 | 0 | 0 | 12 | 0.09 mm | 1.56 mm |
| `joints_2deg` | 13/120 = 10.8 % | 3.3 - 20.0 | -89.2 | -96.7 .. -80.0 | 1 | 0 | 15 | 91 | 0.09 mm | 5.83 mm |
| `joints_3deg` | 6/120 = 5.0 % | 0.8 - 11.7 | -95.0 | -99.2 .. -88.3 | 1 | 0 | 21 | 92 | 0.09 mm | 11.00 mm |
| `joints_1deg_teach` | 113/120 = 94.2 % | 87.5 - 99.2 | -5.8 | -12.5 .. -0.8 | 0 | 0 | 2 | 5 | 4.70 mm | 0.88 mm |
| `joints_1deg_cal` | 120/120 = 100.0 % | 100.0 - 100.0 | +0.0 | +0.0 .. +0.0 | 0 | 0 | 0 | 0 | 2.68 mm | 0.64 mm |
| `joints_2deg_teach` | 81/120 = 67.5 % | 54.2 - 80.0 | -32.5 | -45.8 .. -20.0 | 0 | 0 | 13 | 26 | 9.19 mm | 1.44 mm |
| `joints_2deg_cal` | 120/120 = 100.0 % | 100.0 - 100.0 | +0.0 | +0.0 .. +0.0 | 0 | 0 | 0 | 0 | 5.31 mm | 0.60 mm |
| `joints_3deg_teach` | 58/120 = 48.3 % | 34.2 - 62.5 | -51.7 | -65.8 .. -37.5 | 2 | 0 | 13 | 47 | 13.92 mm | 2.88 mm |
| `joints_3deg_cal` | 120/120 = 100.0 % | 100.0 - 100.0 | +0.0 | +0.0 .. +0.0 | 0 | 0 | 0 | 0 | 7.96 mm | 0.62 mm |
| `realistic_cal` | 120/120 = 100.0 % | 100.0 - 100.0 | +0.0 | +0.0 .. +0.0 | 0 | 0 | 0 | 0 | 2.67 mm | 0.63 mm |

Failure stages: perception = block not detected; wrong block = the chosen detection belongs to another block; grasp = the block never left the table; place = placed outside the tolerance (3 mm across, 5 mm along the rail, 5 deg).
CIs: cluster bootstrap over episodes (3 blocks each), paired with `ideal`.
