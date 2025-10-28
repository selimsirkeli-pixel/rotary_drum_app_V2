# Rotary Drum Filter Model (Polymath → Python) - Updated v2

This version includes:
- Qi input in m3/h (converted internally to m3/s)
- No upper limits on Cs, Drum Length and Drum Diameter
- Drum diameter input instead of radius
- Backwash interval and duration inputs (seconds)
- Head loss estimate shown on sidebar (using Eq.3.12 with a0=0.28, a1=0.65)
- Simulation starts with water level equal to calculated head loss after backwash
- Simulation time default extended to 240 s (4 minutes)
