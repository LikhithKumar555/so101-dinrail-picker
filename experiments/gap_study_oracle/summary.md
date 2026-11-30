# Gap study: ideal vs realistic simulation (oracle perception)

| Profile | Placed | 95 % CI | vs ideal (points) | 95 % CI | perception | wrong block | grasp | place | perception xy (median) | place across (median abs) |
|---|---|---|---|---|---|---|---|---|---|---|
| `joints_2deg_teach` | 69/120 = 57.5 % | 44.2 - 70.8 | +nan | +nan .. +nan | 0 | 0 | 15 | 36 | 9.90 mm | 2.13 mm |
| `joints_3deg_teach` | 51/120 = 42.5 % | 28.3 - 56.7 | +nan | +nan .. +nan | 0 | 0 | 15 | 54 | 14.47 mm | 4.44 mm |

Failure stages: perception = block not detected; wrong block = the chosen detection belongs to another block; grasp = the block never left the table; place = placed outside the tolerance (3 mm across, 5 mm along the rail, 5 deg).
CIs: cluster bootstrap over episodes (3 blocks each), paired with `ideal`.
