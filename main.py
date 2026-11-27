"""
Command-Line Interface (CLI) Entry Point for BTP Project:
Byzantine-Robust Multi-Objective Federated Learning with NSGA-II on UCI HAR.

Usage examples:
    python main.py --rounds 20 --attack label_flipping --byzantine_ratio 0.3
    python main.py --rounds 20 --attack sign_inversion --byzantine_ratio 0.3
    python main.py --rounds 20 --attack gaussian_noise --byzantine_ratio 0.3
"""
import argparse
from run_simulation import run_experiment

def main():
    parser = argparse.ArgumentParser(
        description="Byzantine-Robust Federated Learning with NSGA-II on UCI HAR Dataset"
    )
    parser.add_argument(
        "--rounds", type=int, default=15,
        help="Number of communication rounds (default: 15)"
    )
    parser.add_argument(
        "--attack", type=str, default="label_flipping",
        choices=["label_flipping", "sign_inversion", "gaussian_noise", "scaling"],
        help="Type of Byzantine attack to simulate (default: label_flipping)"
    )
    parser.add_argument(
        "--byzantine_ratio", type=float, default=0.3,
        help="Fraction of participating clients that are malicious (default: 0.3 = 30 percent)"
    )
    parser.add_argument(
        "--clients_per_round", type=int, default=10,
        help="Number of mobile edge clients participating per round (default: 10)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="results",
        help="Directory to save plots, JSON logs, and figures (default: results)"
    )

    args = parser.parse_args()

    run_experiment(
        num_rounds=args.rounds,
        attack_type=args.attack,
        byzantine_ratio=args.byzantine_ratio,
        clients_per_round=args.clients_per_round,
        output_dir=args.output_dir
    )

if __name__ == "__main__":
    main()
