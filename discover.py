import os
import sys

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci

traci.start(["sumo", "-c", "simulation.sumocfg"])

traci.simulationStep()

print("=== TRAFFIC LIGHT IDs ===")
print(traci.trafficlight.getIDList())

tls_id = traci.trafficlight.getIDList()[0]

print("\n=== PHASE LOGIC ===")
print(traci.trafficlight.getAllProgramLogics(tls_id))

print("\n=== ALL LANE IDs ===")
for lane in traci.lane.getIDList():
    print(lane)

traci.close()