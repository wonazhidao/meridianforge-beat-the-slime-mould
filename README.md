# Beat the Slime Mould — MeridianForge

Deterministic geometric railway network optimizer (`entry.py`) built by MeridianForge.

## Summary
- Practice score: **61.0** (5/5 practice cities beaten: Berlin 37.8, Seoul 51.6, Madrid 59.1, Vienna 63.1, Warsaw 93.4)
- Method: Population-weighted MST shrunk by 120-degree Fermat-Steiner points, joint detour/bridge/population chords with intersection planarization, anti-hairpin 2-edge-connected closure (all 50 peaks connected, worst-case bridge share <= 1.5%), followed by continuous non-overlapping 1 km disk cover + Steiner coverage tree, elastic Weiszfeld rubber-band contraction, degree-2 straightening, and binary leaf retraction.
- Most track saved: Replacing a full outer TSP ring and greedy single-cell spurs with a population-weighted Steiner backbone + continuous non-overlapping disk cover + Steiner coverage tree contraction and binary retraction cut score from 78.8 to 61.0.
- Potential failure mode: Unseen cities with unusually expansive suburban rail (>80% sparse population coverage) or near-zero real cut_off_share with many remote counted peaks.
