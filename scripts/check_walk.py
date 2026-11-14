"""Repeatable long-duration, renderer-free locomotion verification."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from go2sim.simulation import Simulation

results=[]
for scene in ['corridor','warehouse','hall']:
    sim=Simulation(scene,render=False)
    try:
        for _ in range(1400):
            sim.physics(.1)
        assert sim.route.laps>=1
        assert sim.min_height>.2 and sim.max_tilt<.35
        result=dict(scene=scene,simulation_seconds=round(sim.data.time,3),laps=sim.route.laps,**sim.metrics())
        results.append(result);print(json.dumps(result),flush=True)
    finally:
        sim.close()
(ROOT/'outputs').mkdir(exist_ok=True)
(ROOT/'outputs/walking_check.json').write_text(json.dumps(results,indent=2))
