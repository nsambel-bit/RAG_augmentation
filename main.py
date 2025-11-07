"""
Main entry point for the RAG Embedding Fine-Tuning System.

This script demonstrates the complete workflow:
1. Generate synthetic QA dataset from corpus
2. Fine-tune embedding model
3. Evaluate and compare baseline vs fine-tuned models
"""

import os
import argparse
from pathlib import Path

from src.dataset_generator import SyntheticDatasetGenerator
from src.fine_tuner import EmbeddingFineTuner, FineTuningConfig
from src.evaluator import RAGEvaluator, EvaluationMetrics
from src.utils import ensure_directory_exists


def main(
    corpus_path: str = "data/sample_corpus.txt",
    base_model: str = "BAAI/bge-small-en-v1.5",
    finetuned_output: str = "./finetuned_bge",
    dataset_output: str = "outputs/synthetic_qa_dataset.json",
    results_output: str = "outputs/retrieval_evaluation_comparison.csv",
    num_questions: int = 10,
    epochs: int = 2,
    batch_size: int = 8,
    skip_generation: bool = False,
    skip_finetuning: bool = False,
    evaluate_baseline_only: bool = False
):
    """
    Run the complete RAG fine-tuning pipeline.
    
    Args:
        corpus_path: Path to the corpus text file
        base_model: Name of the base embedding model
        finetuned_output: Directory to save fine-tuned model
        dataset_output: Path to save/load the synthetic dataset
        results_output: Path to save evaluation results
        num_questions: Number of QA pairs to generate
        epochs: Number of fine-tuning epochs
        batch_size: Fine-tuning batch size
        skip_generation: Skip dataset generation (use existing)
        skip_finetuning: Skip fine-tuning (use existing model)
        evaluate_baseline_only: Only evaluate baseline model
    """
    print("\n" + "="*70)
    print(" RAG EMBEDDING FINE-TUNING SYSTEM")
    print("="*70 + "\n")
    
    # Ensure output directories exist
    ensure_directory_exists("outputs")
    
    # -------------------------------------------------------------------------
    # Step 1: Generate or Load Synthetic QA Dataset
    # -------------------------------------------------------------------------
    print("\n" + "-"*70)
    print("STEP 1: SYNTHETIC QA DATASET GENERATION")
    print("-"*70 + "\n")
    
    if skip_generation and os.path.exists(dataset_output):
        print(f"Loading existing dataset from: {dataset_output}")
        qa_dataset = SyntheticDatasetGenerator.from_json(dataset_output)
        print(f"[OK] Loaded {len(qa_dataset.queries)} queries from existing dataset")
    else:
        print(f"Generating synthetic QA dataset from corpus: {corpus_path}")
        generator = SyntheticDatasetGenerator(
            corpus_path=corpus_path,
            embed_model=base_model
        )
        
        # Create sample dataset (for demonstration)
        # For production, use: qa_dataset = generator.generate_dataset(num_questions, dataset_output)
        qa_dataset = generator.create_sample_dataset(output_path=dataset_output)
        print(f"[OK] Dataset generated with {len(qa_dataset.queries)} queries")
    
    # -------------------------------------------------------------------------
    # Step 2: Fine-Tune Embedding Model
    # -------------------------------------------------------------------------
    if not evaluate_baseline_only:
        print("\n" + "-"*70)
        print("STEP 2: EMBEDDING MODEL FINE-TUNING")
        print("-"*70 + "\n")
        
        if skip_finetuning and os.path.exists(finetuned_output):
            print(f"Using existing fine-tuned model from: {finetuned_output}")
        else:
            print(f"Fine-tuning {base_model}...")
            tuner = EmbeddingFineTuner(
                base_model=base_model,
                output_path=finetuned_output
            )
            
            tuner.finetune(
                qa_dataset=qa_dataset,
                epochs=epochs,
                batch_size=batch_size,
                show_progress_bar=True
            )
            print(f"[OK] Fine-tuning complete")
    
    # -------------------------------------------------------------------------
    # Step 3: Evaluate and Compare Models
    # -------------------------------------------------------------------------
    print("\n" + "-"*70)
    print("STEP 3: EVALUATION AND COMPARISON")
    print("-"*70 + "\n")
    
    evaluator = RAGEvaluator(
        corpus_path=corpus_path,
        similarity_top_k=5
    )
    
    if evaluate_baseline_only:
        # Evaluate baseline only
        results_df = evaluator.evaluate_baseline_only(
            base_model=base_model,
            qa_dataset=qa_dataset,
            output_csv=results_output.replace('.csv', '_baseline.csv'),
            show_progress=True
        )
        
        # Interpret results
        print("\nINTERPRETATION:")
        print(f"Hit Rate: {EvaluationMetrics.interpret_hit_rate(results_df.loc[0, 'Baseline Model'])}")
        print(f"MRR: {EvaluationMetrics.interpret_mrr(results_df.loc[1, 'Baseline Model'])}")
    else:
        # Compare baseline and fine-tuned
        results_df = evaluator.compare_models(
            base_model=base_model,
            finetuned_model=finetuned_output,
            qa_dataset=qa_dataset,
            output_csv=results_output,
            show_progress=True
        )
        
        # Interpret results
        print("\nINTERPRETATION:")
        print(f"Baseline Hit Rate: {EvaluationMetrics.interpret_hit_rate(results_df.loc[0, 'Baseline Model'])}")
        print(f"Fine-Tuned Hit Rate: {EvaluationMetrics.interpret_hit_rate(results_df.loc[0, 'Fine-Tuned Model'])}")
        print(f"\nBaseline MRR: {EvaluationMetrics.interpret_mrr(results_df.loc[1, 'Baseline Model'])}")
        print(f"Fine-Tuned MRR: {EvaluationMetrics.interpret_mrr(results_df.loc[1, 'Fine-Tuned Model'])}")
    
    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)
    print(f"\n[OK] Dataset: {dataset_output}")
    if not evaluate_baseline_only:
        print(f"[OK] Fine-tuned Model: {finetuned_output}")
    print(f"[OK] Results: {results_output if not evaluate_baseline_only else results_output.replace('.csv', '_baseline.csv')}")
    print("\n" + "="*70 + "\n")


def example_custom_workflow():
    """
    Example demonstrating custom workflow with individual components.
    """
    print("\n" + "="*70)
    print("EXAMPLE: CUSTOM WORKFLOW")
    print("="*70 + "\n")
    
    # 1. Create a custom dataset
    print("1. Creating custom dataset...")
    generator = SyntheticDatasetGenerator(
        corpus_path="data/sample_corpus.txt",
        embed_model="BAAI/bge-small-en-v1.5"
    )
    
    # Custom queries and corpus
    custom_queries = [
        "What is the Andromeda Galaxy?",
        "How far is Andromeda from the Milky Way?",
        "When will the Milky Way and Andromeda collide?"
    ]
    
    custom_corpus = {
        "doc_0": "The Andromeda Galaxy is 2.5 million light-years away and will collide with the Milky Way in 4.5 billion years."
    }
    
    custom_dataset = generator.generate_from_custom_data(
        queries=custom_queries,
        relevant_doc_ids=[["doc_0"], ["doc_0"], ["doc_0"]],
        corpus_dict=custom_corpus,
        output_path="outputs/custom_dataset.json"
    )
    
    # 2. Fine-tune with custom configuration
    print("\n2. Fine-tuning with custom configuration...")
    config = FineTuningConfig.quick_config()
    
    tuner = EmbeddingFineTuner(
        base_model="BAAI/bge-small-en-v1.5",
        output_path="./custom_finetuned_model"
    )
    
    tuner.finetune(
        qa_dataset=custom_dataset,
        epochs=config.epochs,
        batch_size=config.batch_size
    )
    
    # 3. Quick evaluation
    print("\n3. Quick evaluation...")
    evaluator = RAGEvaluator(corpus_path="data/sample_corpus.txt")
    hit_rate, mrr = evaluator.quick_evaluate(
        model_path="./custom_finetuned_model",
        qa_dataset=custom_dataset,
        is_finetuned=True
    )
    
    print(f"\nResults: Hit Rate = {hit_rate:.4f}, MRR = {mrr:.4f}")
    print("\n" + "="*70 + "\n")


def example_baseline_only():
    """
    Example demonstrating baseline evaluation only.
    """
    print("\n" + "="*70)
    print("EXAMPLE: BASELINE EVALUATION ONLY")
    print("="*70 + "\n")
    
    # Generate or load dataset
    generator = SyntheticDatasetGenerator(
        corpus_path="data/sample_corpus.txt",
        embed_model="BAAI/bge-small-en-v1.5"
    )
    qa_dataset = generator.create_sample_dataset()
    
    # Evaluate baseline
    evaluator = RAGEvaluator(corpus_path="data/sample_corpus.txt")
    results_df = evaluator.evaluate_baseline_only(
        base_model="BAAI/bge-small-en-v1.5",
        qa_dataset=qa_dataset,
        output_csv="outputs/baseline_only_results.csv"
    )
    
    print(f"\nBaseline Results:\n{results_df.to_string(index=False)}")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RAG Embedding Fine-Tuning System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete pipeline
  python main.py
  
  # Use custom corpus
  python main.py --corpus data/my_corpus.txt
  
  # Skip dataset generation (use existing)
  python main.py --skip-generation
  
  # Evaluate baseline only
  python main.py --baseline-only
  
  # Custom configuration
  python main.py --epochs 5 --batch-size 16 --num-questions 20
        """
    )
    
    parser.add_argument(
        "--corpus",
        type=str,
        default="data/sample_corpus.txt",
        help="Path to corpus text file"
    )
    
    parser.add_argument(
        "--base-model",
        type=str,
        default="BAAI/bge-small-en-v1.5",
        help="Base embedding model name"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="./finetuned_bge",
        help="Directory for fine-tuned model"
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        default="outputs/synthetic_qa_dataset.json",
        help="Path to save/load dataset"
    )
    
    parser.add_argument(
        "--results",
        type=str,
        default="outputs/retrieval_evaluation_comparison.csv",
        help="Path to save results CSV"
    )
    
    parser.add_argument(
        "--num-questions",
        type=int,
        default=10,
        help="Number of QA pairs to generate"
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Number of training epochs"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Training batch size"
    )
    
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Skip dataset generation (use existing)"
    )
    
    parser.add_argument(
        "--skip-finetuning",
        action="store_true",
        help="Skip fine-tuning (use existing model)"
    )
    
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Evaluate baseline model only"
    )
    
    parser.add_argument(
        "--example",
        type=str,
        choices=["custom", "baseline"],
        help="Run example workflow"
    )
    
    args = parser.parse_args()
    
    # Run example if specified
    if args.example == "custom":
        example_custom_workflow()
    elif args.example == "baseline":
        example_baseline_only()
    else:
        # Run main pipeline
        main(
            corpus_path=args.corpus,
            base_model=args.base_model,
            finetuned_output=args.output,
            dataset_output=args.dataset,
            results_output=args.results,
            num_questions=args.num_questions,
            epochs=args.epochs,
            batch_size=args.batch_size,
            skip_generation=args.skip_generation,
            skip_finetuning=args.skip_finetuning,
            evaluate_baseline_only=args.baseline_only
        )

