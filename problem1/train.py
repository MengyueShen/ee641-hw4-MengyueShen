"""
Training script for Value Iteration and Q-Iteration.
"""

import numpy as np
import argparse
import json
import os
from environment import GridWorldEnv
from value_iteration import ValueIteration
from q_iteration import QIteration


def main():
    """
    Run both algorithms and save results.
    """
    parser = argparse.ArgumentParser(description='Train RL algorithms on GridWorld')
    parser.add_argument('--seed', type=int, default=641, help='Random seed')
    parser.add_argument('--gamma', type=float, default=0.95, help='Discount factor')
    parser.add_argument('--epsilon', type=float, default=1e-4, help='Convergence threshold')
    parser.add_argument('--max_iter', type=int, default=1000, help='Maximum iterations')
    args = parser.parse_args()

    # Create results directory
    os.makedirs('results', exist_ok=True)
    os.makedirs('results/visualizations', exist_ok=True)

    # Initialize environment with seed
    env = GridWorldEnv(seed=args.seed)
    
    # Run Value Iteration
    print("Running Value Iteration...")
    vi = ValueIteration(env, gamma=args.gamma, epsilon=args.epsilon)
    vi_values, vi_iterations, vi_history = vi.solve(max_iterations=args.max_iter)
    vi_policy = vi.extract_policy(vi_values)
    
    # Save VI results
    np.savez('results/value_iteration.npz',
             values=vi_values,
             policy=vi_policy,
             iterations=vi_iterations,
             convergence_history=vi_history)
    print(f"Value Iteration converged in {vi_iterations} iterations")
    
    # Run Q-Iteration
    print("\nRunning Q-Iteration...")
    qi = QIteration(env, gamma=args.gamma, epsilon=args.epsilon)
    qi_q_values, qi_iterations, qi_history = qi.solve(max_iterations=args.max_iter)
    qi_policy = qi.extract_policy(qi_q_values)
    qi_values = qi.extract_values(qi_q_values)
    
    # Save QI results
    np.savez('results/q_iteration.npz',
             q_values=qi_q_values,
             values=qi_values,
             policy=qi_policy,
             iterations=qi_iterations,
             convergence_history=qi_history)
    print(f"Q-Iteration converged in {qi_iterations} iterations")
    
    # Compare algorithms
    print("\n" + "=" * 50)
    print("Comparison Results:")
    print("=" * 50)
    print(f"Value Iteration: {vi_iterations} iterations")
    print(f"Q-Iteration: {qi_iterations} iterations")
    
    # Check if policies match
    policy_match = np.array_equal(vi_policy, qi_policy)
    print(f"\nPolicies match: {policy_match}")
    
    # Check value function differences
    value_diff = np.max(np.abs(vi_values - qi_values))
    print(f"Max value difference: {value_diff:.6f}")
    
    # Save comparison results
    comparison = {
        'vi_iterations': int(vi_iterations),
        'qi_iterations': int(qi_iterations),
        'policies_match': bool(policy_match),
        'max_value_diff': float(value_diff)
    }
    
    with open('results/comparison.json', 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print("\nResults saved to results/ directory")


if __name__ == '__main__':
    main()