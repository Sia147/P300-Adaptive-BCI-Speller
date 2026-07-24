import evaluation
import visualizer

# 1. Run evaluation suite to compute metrics
suite = evaluation.BCIBenchmarkSuite()
suite.execute_calibration(snr_db=6.0)

results = {
    "epoch_metrics": suite.run_epoch_level_evaluation(),
    "exp1_fixed_vs_adaptive": suite.run_experiment_1_fixed_vs_adaptive(),
    "exp2_xdawn_ablation": suite.run_experiment_2_xdawn_ablation(),
    "exp3_repetition_sweep": suite.run_experiment_3_repetition_sweep(),
    "exp4_snr_robustness": suite.run_experiment_4_snr_robustness(),
    "exp5_threshold_sweep": suite.run_experiment_5_threshold_sweep()
}

# 2. Render figures, summary tables, and PDF report
artifacts = visualizer.generate_report(results, output_dir="results")