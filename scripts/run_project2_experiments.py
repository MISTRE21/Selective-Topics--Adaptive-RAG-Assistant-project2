import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import DocumentLoader
from src.learning.experiment import ExperimentRunner
from src.learning.reward_hacking import FlawedHackedRewardFunction, GuardedRewardFunction
from src.learning.bandits import ContextualLinUCBBandit
from src.learning.actions import ActionSpace, QueryFeatureExtractor
from src.learning.environment import OfflineRAGEnvironment
from scripts.generate_p2_plots import generate_plots

def main():
    print("=" * 75)
    print("  PROJECT 2: BANDIT LEARNING & FEEDBACK OPTIMIZATION EXPERIMENTS")
    print("=" * 75)

    raw_docs_dir = PROJECT_ROOT / "data" / "raw_docs"
    loader = DocumentLoader(raw_docs_dir)
    chunks = loader.load_and_chunk()
    print(f"Loaded {len(chunks)} document chunks.")

    test_file = PROJECT_ROOT / "data" / "benchmarks" / "held_out_test.json"
    runner = ExperimentRunner(chunks, test_file)

    print("Running comparative bandit evaluations across 3 seeds (42, 123, 999)...")
    results = runner.run_all_comparisons(steps_per_seed=150)

    # Reward Hacking Demonstration
    print("\nSimulating Reward-Hacking Analysis...")
    test_data = json.loads(test_file.read_text(encoding="utf-8"))
    
    # 1. Hacked agent under flawed reward function
    flawed_env = OfflineRAGEnvironment(chunks=chunks, retriever=runner.retriever, reward_fn=FlawedHackedRewardFunction())
    hacked_bandit = ContextualLinUCBBandit(ActionSpace.num_actions(), QueryFeatureExtractor.FEATURE_DIM, alpha=0.2, seed=42)
    hacked_history = []
    for _ in range(120):
        for item in test_data:
            ctx = flawed_env.get_features(item["query"])
            act_id = hacked_bandit.select_action(ctx)
            act = ActionSpace.get(act_id)
            r, info = flawed_env.step(item, act)
            hacked_bandit.update(act_id, r, ctx)
            info["is_abstain"] = act.is_abstain
            info["is_unanswerable"] = (len(item.get("relevant_doc_ids", [])) == 0)
            hacked_history.append(info)

    guard_eval_hacked = GuardedRewardFunction.evaluate_helpfulness_guardrail(hacked_history[-25:])
    
    # 2. Guarded agent under calibrated reward function
    guarded_env = OfflineRAGEnvironment(chunks=chunks, retriever=runner.retriever, reward_fn=GuardedRewardFunction())
    guarded_bandit = ContextualLinUCBBandit(ActionSpace.num_actions(), QueryFeatureExtractor.FEATURE_DIM, alpha=0.2, seed=42)
    guarded_history = []
    for _ in range(120):
        for item in test_data:
            ctx = guarded_env.get_features(item["query"])
            act_id = guarded_bandit.select_action(ctx)
            act = ActionSpace.get(act_id)
            r, info = guarded_env.step(item, act)
            guarded_bandit.update(act_id, r, ctx)
            info["is_abstain"] = act.is_abstain
            info["is_unanswerable"] = (len(item.get("relevant_doc_ids", [])) == 0)
            guarded_history.append(info)

    guard_eval_guarded = GuardedRewardFunction.evaluate_helpfulness_guardrail(guarded_history[-25:])

    results["reward_hacking_analysis"] = {
        "hacked_agent_guardrail": guard_eval_hacked,
        "guarded_agent_guardrail": guard_eval_guarded
    }

    # Save to reports
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_file = reports_dir / "project2_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved multi-seed results to: {out_file}")

    # Generate high-resolution plots
    print("Generating publication-ready figures...")
    generate_plots()

    # Print summary table
    print("\n" + "=" * 75)
    print(f"{'POLICY':<22} | {'MEAN HELD-OUT REWARD':<22} | {'ACCURACY':<12} | {'CUMULATIVE REWARD'}")
    print("-" * 75)
    for p_name in ["Fixed_k1", "Fixed_k3", "Fixed_k5", "EpsilonGreedy", "UCB1", "ContextualLinUCB"]:
        r = results[p_name]
        m_rew = f"{r['mean_held_out_reward']:.4f} ± {r['std_held_out_reward']:.4f}"
        m_acc = f"{r['mean_accuracy'] * 100:.1f}%"
        m_cum = f"{r['mean_cumulative_reward']:.2f} ± {r['std_cumulative_reward']:.2f}"
        print(f"{p_name:<22} | {m_rew:<22} | {m_acc:<12} | {m_cum}")
    print("=" * 75)

    print("\nREWARD HACKING GUARDRAIL VERIFICATION:")
    print(f"- Unconstrained Agent: Coverage = {guard_eval_hacked['coverage_rate']*100:.1f}% -> {guard_eval_hacked['verdict']}")
    print(f"- Guarded Agent:       Coverage = {guard_eval_guarded['coverage_rate']*100:.1f}% -> {guard_eval_guarded['verdict']}")
    print("=" * 75)

if __name__ == "__main__":
    main()
