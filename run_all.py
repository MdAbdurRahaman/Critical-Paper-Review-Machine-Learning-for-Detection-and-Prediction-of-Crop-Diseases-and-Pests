"""
Master Execution Pipeline for Spatio-Temporal Disease Forecasting in Bangladesh
Automates the full experimental and operational workflow:
1. Benchmark dataset synthesis / validation
2. Model training and checkpointing (RQ1)
3. Multi-model ablation benchmarking (RQ2)
4. Feature importance and temporal attention extraction (RQ3)
5. Publication figure generation
6. Launching interactive web dashboard
"""

import os
import sys
import json
import argparse
import logging
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("MasterPipeline")


def main():
    parser = argparse.ArgumentParser(description="Run full Spatio-Temporal Disease Forecasting Pipeline")
    parser.add_argument("--epochs", type=int, default=8, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for training and eval")
    parser.add_argument("--num_samples", type=int, default=800, help="Total number of benchmark samples")
    parser.add_argument("--skip_ablation", action="store_true", help="Skip baseline ablation suite")
    parser.add_argument("--run_dashboard", action="store_true", help="Start FastAPI dashboard at end of pipeline")
    parser.add_argument("--port", type=int, default=8000, help="Port for dashboard server")
    args = parser.parse_args()

    start_time = time.time()
    logger.info("=" * 70)
    logger.info("STARTING SPATIO-TEMPORAL CROP DISEASE FORECASTING PIPELINE")
    logger.info("Bangladesh Flash Flood & Calamity Study (SPOT Framework)")
    logger.info("=" * 70)

    # 1. Dataset Generation
    logger.info("\n--- STEP 1: Dataset Generation & Preprocessing ---")
    from data.synthetic_generator import BangladeshBenchmarkDatasetGenerator
    generator = BangladeshBenchmarkDatasetGenerator(seed=42)
    data_paths = generator.generate_full_dataset(
        num_samples=args.num_samples,
        output_dir="data/processed",
        calamity_ratio=0.40
    )

    # 2. Model Training & Evaluation (RQ1)
    logger.info("\n--- STEP 2: Training Full Proposed Hybrid CNN-LSTM Model (RQ1) ---")
    from training.train import train_model
    from models.hybrid_model import HybridCNNLSTMAttention
    from data.dataset import get_dataloaders
    from training.evaluate import evaluate_model

    hybrid_model = HybridCNNLSTMAttention()
    trained_hybrid, history = train_model(
        model=hybrid_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_path="results/checkpoints/best_model.pt"
    )

    _, _, test_loader, _ = get_dataloaders(batch_size=args.batch_size)
    rq1_metrics = evaluate_model(trained_hybrid, test_loader)

    logger.info("\n" + "=" * 50)
    logger.info("RQ1 (Feasibility) Evaluation Results:")
    logger.info(f"  - Out-of-Sample Accuracy: {rq1_metrics['accuracy']:.2%}")
    logger.info(f"  - Recall / Sensitivity:   {rq1_metrics['recall_sensitivity']:.2%}")
    logger.info(f"  - Precision:              {rq1_metrics['precision']:.2%}")
    logger.info(f"  - F1-Score:               {rq1_metrics['f1_score']:.4f}")
    logger.info(f"  - ROC-AUC:                {rq1_metrics['roc_auc']:.4f}")
    logger.info(f"  - PR-AUC:                 {rq1_metrics['pr_auc']:.4f}")
    logger.info(f"  - Brier Score:            {rq1_metrics['brier_score']:.4f}")
    logger.info(f"  - Severity RMSE:          {rq1_metrics['severity_rmse']:.4f}")
    logger.info("=" * 50)

    # 3. Ablation Study (RQ2)
    if not args.skip_ablation:
        logger.info("\n--- STEP 3: Multi-Model Ablation Study (RQ2) ---")
        from training.ablation import run_full_ablation_study, print_ablation_table
        ablation_results = run_full_ablation_study(
            epochs=args.epochs,
            batch_size=args.batch_size,
            results_dir="results"
        )
        print_ablation_table(ablation_results)
    else:
        logger.info("Skipping ablation study as requested.")

    # 4. Feature Importance & Temporal Attention (RQ3)
    logger.info("\n--- STEP 4: Feature Importance & Temporal Attention Analysis (RQ3) ---")
    from explainability.feature_importance import run_full_feature_importance_analysis
    fi_results = run_full_feature_importance_analysis(
        trained_hybrid,
        test_loader,
        output_path="results/feature_importance.json"
    )

    logger.info("\nTop 5 Predictive Indicators (Ranked by Delta-AUC):")
    for rank, (feat, score) in enumerate(fi_results["permutation_importance"]["perm_importance_delta_auc"].items(), 1):
        if rank > 5:
            break
        logger.info(f"  {rank}. {feat}: +{score:.4f} Delta-AUC")

    # 5. Scientific Figure Generation
    logger.info("\n--- STEP 5: Generating Scientific Figures ---")
    from explainability.visualizer import generate_all_scientific_figures
    generate_all_scientific_figures(
        ablation_path="results/ablation_results.json",
        fi_path="results/feature_importance.json",
        output_dir="results/figures"
    )

    total_time = time.time() - start_time
    logger.info(f"\nPipeline finished in {total_time:.1f} seconds.")
    logger.info("All checkpoints saved to: results/checkpoints/")
    logger.info("All scientific plots saved to: results/figures/")

    # 6. Dashboard Launch (Optional)
    if args.run_dashboard:
        logger.info(f"\n--- Launching GeoCrop-Delta Web Dashboard on http://127.0.0.1:{args.port} ---")
        import uvicorn
        from app.server import app
        uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
