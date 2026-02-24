import os
import sys

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci

SUMO_CONFIG = "simulation.sumocfg"

def run_baseline():
    print("=" * 60)
    print("  Fixed-Time Signal Baseline (No AI)")
    print("=" * 60)

    sumo_cmd = [
        "sumo",
        "-c", SUMO_CONFIG,
        "--no-step-log",
        "--waiting-time-memory", "1000",
    ]
    traci.start(sumo_cmd)

    step          = 0
    total_waiting = 0.0
    total_halted  = 0
    total_arrived = 0

    while traci.simulation.getMinExpectedNumber() > 0 and step < 1090:
        traci.simulationStep()
        step += 1

        # Collect stats
        for vid in traci.vehicle.getIDList():
            try:
                total_waiting += traci.vehicle.getAccumulatedWaitingTime(vid)
            except:
                pass

        total_halted  += traci.vehicle.getIDCount()
        total_arrived += traci.simulation.getArrivedNumber()

        if step % 100 == 0:
            vehicles = traci.vehicle.getIDCount()
            waiting  = sum(
                traci.vehicle.getWaitingTime(v)
                for v in traci.vehicle.getIDList()
            )
            print(f"Step: {step:4d} | Vehicles: {vehicles:3d} | Waiting: {waiting:.1f}s")

    traci.close()

    avg_waiting = total_waiting / max(step, 1)

    print("\n" + "=" * 60)
    print("  BASELINE RESULTS (Fixed-Time Signal)")
    print("=" * 60)
    print(f"  Steps completed  : {step}")
    print(f"  Avg waiting/step : {avg_waiting:.2f}s")
    print(f"  Vehicles arrived : {total_arrived}")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("  COMPARISON: Fixed Timer vs RL Agent")
    print("=" * 60)
    print(f"  Fixed-Time avg wait : {avg_waiting:.2f}s")
    print(f"  RL Agent avg wait   : 25.58s")
    improvement = ((avg_waiting - 25.58) / avg_waiting) * 100
    print(f"  Improvement        : {improvement:.1f}%")
    if improvement > 0:
        print("  ✅ RL Agent is BETTER than fixed-time signal!")
    else:
        print("  ❌ Fixed-time signal performed better - more training needed")
    print("=" * 60)

if __name__ == "__main__":
    run_baseline()