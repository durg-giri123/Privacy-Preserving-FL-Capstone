"""
CLI Runner to execute Federated Learning experiments and generate Table 4 & 5 results.
Usage:
    python run_simulation.py --dataset MNIST --rounds 5 --alpha 0.1
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import pandas as pd
from fl_engine import FederatedSimulationEngine

def main():
    parser = argparse.ArgumentParser(description="Privacy-Preserving FL Benchmark Runner")
    parser.add_argument("--dataset", type=str, default="MNIST", choices=["MNIST", "CIFAR10"])
    parser.add_argument("--rounds", type=int, default=5, help="Number of federated rounds")
    parser.add_argument("--clients", type=int, default=10, help="Number of clients")
    parser.add_argument("--alpha", type=float, default=0.1, help="Dirichlet skew parameter (0.1, 0.5, 1.0)")
    parser.add_argument("--mode", type=str, default="proposed", choices=[
        "proposed", "fedavg", "fedprox", "fedper", "no_head", "no_leftovers", "same_upload"
    ])
    args = parser.parse_args()

    print("=" * 60)
    print(f"🚀 Running Federated Learning: Mode={args.mode.upper()}")
    print(f"Dataset: {args.dataset} | Clients: {args.clients} | Skew (α): {args.alpha} | Rounds: {args.rounds}")
    print("=" * 60)

    def print_status(r, summary):
        print(f"Round {r:02d}/{args.rounds:02d} | Avg Acc: {summary['avg_acc']:5.2f}% | "
              f"Worst 10%: {summary['worst_10_acc']:5.2f}% | Data Saved: {summary['data_saved_pct']:5.1f}% | "
              f"Comm Time: {summary['comm_time_s']:4.1f}s")

    engine = FederatedSimulationEngine(
        dataset_name=args.dataset,
        num_clients=args.clients,
        alpha=args.alpha,
        num_rounds=args.rounds,
        mode=args.mode,
        seed=42
    )

    history = engine.run_simulation(status_callback=print_status)

    os.makedirs("./results", exist_ok=True)
    out_file = f"./results/{args.mode}_{args.dataset}_alpha{args.alpha}.json"
    with open(out_file, "w") as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 60)
    print(f"✅ Simulation complete! Results saved to {out_file}")
    print("=" * 60)

if __name__ == "__main__":
    main()
