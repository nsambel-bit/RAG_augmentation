"""
RAG Evaluation Framework.

This module provides functionality to evaluate and compare retrieval performance
between baseline and fine-tuned embedding models.
"""

import os
import asyncio
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Document
from llama_index.core.evaluation import RetrieverEvaluator, EmbeddingQAFinetuneDataset
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import tempfile

from src.utils import load_corpus, save_results, format_metrics


class RAGEvaluator:
    """
    Evaluates retrieval performance of embedding models.
    """
    
    def __init__(
        self,
        corpus_path: str,
        similarity_top_k: int = 5
    ):
        """
        Initialize the evaluator.
        
        Args:
            corpus_path: Path to the corpus text file
            similarity_top_k: Number of top results to retrieve for evaluation
        """
        self.corpus_path = corpus_path
        self.similarity_top_k = similarity_top_k
        
        # Validate corpus exists
        if not os.path.exists(corpus_path):
            raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
        
        # Load corpus
        self.corpus_content = load_corpus(corpus_path)
        
        print(f"Initialized RAGEvaluator")
        print(f"  Corpus: {corpus_path}")
        print(f"  Similarity Top-K: {similarity_top_k}")
    
    def _load_documents(self) -> List[Document]:
        """
        Load documents from the corpus.
        
        Returns:
            List of Document objects
        """
        # Create a temporary directory to work with SimpleDirectoryReader
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_file = os.path.join(temp_dir, "corpus.txt")
            with open(temp_file, 'w', encoding='utf-8') as f:
                f.write(self.corpus_content)
            
            reader = SimpleDirectoryReader(input_files=[temp_file])
            documents = reader.load_data()
        
        return documents
    
    def evaluate_model(
        self,
        embed_model: HuggingFaceEmbedding,
        qa_dataset: EmbeddingQAFinetuneDataset,
        model_name: str = "Model",
        show_progress: bool = True
    ) -> Dict[str, float]:
        """
        Evaluate a single embedding model using text-based matching.
        
        Args:
            embed_model: The embedding model to evaluate
            qa_dataset: The QA dataset for evaluation
            model_name: Name for display purposes
            show_progress: Whether to show progress during evaluation
            
        Returns:
            Dictionary containing evaluation metrics (hit_rate, mrr)
        """
        print(f"\n{'='*60}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*60}")
        
        try:
            # Load documents
            documents = self._load_documents()
            
            # Create index with the embedding model
            print(f"Building vector index...")
            index = VectorStoreIndex.from_documents(
                documents,
                embed_model=embed_model,
                show_progress=show_progress
            )
            
            # Create retriever
            retriever = index.as_retriever(similarity_top_k=self.similarity_top_k)
            
            # Manual evaluation using text-based matching
            print(f"Running evaluation on {len(qa_dataset.queries)} queries...")
            
            hit_count = 0
            mrr_sum = 0.0
            num_queries = len(qa_dataset.queries)
            
            # Progress tracking
            from tqdm import tqdm
            query_items = list(qa_dataset.queries.items())
            
            for query_id, query_text in (tqdm(query_items, desc="Evaluating") if show_progress else query_items):
                # Get expected document content
                expected_doc_ids = qa_dataset.relevant_docs[query_id]
                expected_texts = [qa_dataset.corpus[doc_id] for doc_id in expected_doc_ids]
                
                # Retrieve documents
                retrieved_nodes = retriever.retrieve(query_text)
                
                # Check if any retrieved document matches expected (text-based)
                found = False
                rank = 0
                for i, node in enumerate(retrieved_nodes):
                    retrieved_text = node.get_content()
                    # Check if retrieved text contains significant overlap with expected
                    for expected_text in expected_texts:
                        # Text overlap check: first 200 chars should match
                        expected_start = expected_text[:200].strip()
                        retrieved_start = retrieved_text[:200].strip()
                        if expected_start in retrieved_text or retrieved_start in expected_text:
                            found = True
                            rank = i + 1
                            break
                    if found:
                        break
                
                if found:
                    hit_count += 1
                    mrr_sum += 1.0 / rank
            
            # Calculate final metrics
            metrics = {
                'hit_rate': hit_count / num_queries if num_queries > 0 else 0.0,
                'mrr': mrr_sum / num_queries if num_queries > 0 else 0.0
            }
            
            print(f"\n[OK] Evaluation complete!")
            print(f"  Hits: {hit_count}/{num_queries}")
            print(format_metrics(metrics))
            
            return metrics
            
        except Exception as e:
            raise RuntimeError(f"Error during evaluation: {e}")
    
    def compare_models(
        self,
        base_model: str,
        finetuned_model: str,
        qa_dataset: EmbeddingQAFinetuneDataset,
        output_csv: Optional[str] = None,
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Compare baseline and fine-tuned models.
        
        Args:
            base_model: Name or path of the base embedding model
            finetuned_model: Path to the fine-tuned model
            qa_dataset: The QA dataset for evaluation
            output_csv: Optional path to save results CSV
            show_progress: Whether to show progress during evaluation
            
        Returns:
            DataFrame with comparative results
        """
        print(f"\n{'#'*60}")
        print(f"# COMPARATIVE EVALUATION")
        print(f"{'#'*60}\n")
        
        # Initialize models
        print("Loading models...")
        base_embed_model = HuggingFaceEmbedding(model_name=base_model)
        finetuned_embed_model = HuggingFaceEmbedding(model_name=finetuned_model)
        
        # Evaluate baseline model
        base_metrics = self.evaluate_model(
            base_embed_model,
            qa_dataset,
            model_name=f"Baseline ({base_model})",
            show_progress=show_progress
        )
        
        # Evaluate fine-tuned model
        finetuned_metrics = self.evaluate_model(
            finetuned_embed_model,
            qa_dataset,
            model_name="Fine-Tuned Model",
            show_progress=show_progress
        )
        
        # Create comparison DataFrame
        results_df = pd.DataFrame({
            'Metric': ['Hit Rate (Recall@5)', 'MRR (Mean Reciprocal Rank)'],
            'Baseline Model': [base_metrics['hit_rate'], base_metrics['mrr']],
            'Fine-Tuned Model': [finetuned_metrics['hit_rate'], finetuned_metrics['mrr']]
        })
        
        # Calculate improvements
        results_df['Improvement'] = (
            (results_df['Fine-Tuned Model'] - results_df['Baseline Model']) / 
            results_df['Baseline Model'] * 100
        ).round(2).astype(str) + '%'
        
        # Display results
        print(f"\n{'='*60}")
        print("COMPARATIVE RESULTS")
        print(f"{'='*60}\n")
        print(results_df.to_markdown(index=False))
        print(f"\n{'='*60}\n")
        
        # Save results if requested
        if output_csv:
            save_results(results_df, output_csv)
        
        return results_df
    
    def evaluate_baseline_only(
        self,
        base_model: str,
        qa_dataset: EmbeddingQAFinetuneDataset,
        output_csv: Optional[str] = None,
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Evaluate only the baseline model.
        
        Args:
            base_model: Name or path of the base embedding model
            qa_dataset: The QA dataset for evaluation
            output_csv: Optional path to save results CSV
            show_progress: Whether to show progress during evaluation
            
        Returns:
            DataFrame with baseline results
        """
        print(f"\n{'#'*60}")
        print(f"# BASELINE EVALUATION")
        print(f"{'#'*60}\n")
        
        # Initialize model
        print("Loading baseline model...")
        base_embed_model = HuggingFaceEmbedding(model_name=base_model)
        
        # Evaluate
        base_metrics = self.evaluate_model(
            base_embed_model,
            qa_dataset,
            model_name=f"Baseline ({base_model})",
            show_progress=show_progress
        )
        
        # Create DataFrame
        results_df = pd.DataFrame({
            'Metric': ['Hit Rate (Recall@5)', 'MRR (Mean Reciprocal Rank)'],
            'Baseline Model': [base_metrics['hit_rate'], base_metrics['mrr']]
        })
        
        # Display results
        print(f"\n{'='*60}")
        print("BASELINE RESULTS")
        print(f"{'='*60}\n")
        print(results_df.to_markdown(index=False))
        print(f"\n{'='*60}\n")
        
        # Save results if requested
        if output_csv:
            save_results(results_df, output_csv)
        
        return results_df
    
    def quick_evaluate(
        self,
        model_path: str,
        qa_dataset: EmbeddingQAFinetuneDataset,
        is_finetuned: bool = False
    ) -> Tuple[float, float]:
        """
        Quick evaluation returning just the metrics.
        
        Args:
            model_path: Path to the model
            qa_dataset: The QA dataset for evaluation
            is_finetuned: Whether this is a fine-tuned model
            
        Returns:
            Tuple of (hit_rate, mrr)
        """
        embed_model = HuggingFaceEmbedding(model_name=model_path)
        model_name = "Fine-Tuned Model" if is_finetuned else "Baseline Model"
        
        metrics = self.evaluate_model(
            embed_model,
            qa_dataset,
            model_name=model_name,
            show_progress=False
        )
        
        return metrics['hit_rate'], metrics['mrr']


class EvaluationMetrics:
    """
    Helper class for working with evaluation metrics.
    """
    
    @staticmethod
    def calculate_improvement(baseline: float, improved: float) -> float:
        """
        Calculate percentage improvement.
        
        Args:
            baseline: Baseline metric value
            improved: Improved metric value
            
        Returns:
            Percentage improvement
        """
        if baseline == 0:
            return 0.0
        return ((improved - baseline) / baseline) * 100
    
    @staticmethod
    def interpret_hit_rate(hit_rate: float) -> str:
        """
        Interpret hit rate score.
        
        Args:
            hit_rate: Hit rate value (0-1)
            
        Returns:
            Interpretation string
        """
        if hit_rate >= 0.95:
            return "Excellent - Nearly all queries retrieve relevant documents"
        elif hit_rate >= 0.85:
            return "Good - Most queries retrieve relevant documents"
        elif hit_rate >= 0.70:
            return "Fair - Decent retrieval performance"
        elif hit_rate >= 0.50:
            return "Poor - Many queries miss relevant documents"
        else:
            return "Very Poor - Significant retrieval issues"
    
    @staticmethod
    def interpret_mrr(mrr: float) -> str:
        """
        Interpret MRR score.
        
        Args:
            mrr: MRR value (0-1)
            
        Returns:
            Interpretation string
        """
        if mrr >= 0.90:
            return "Excellent - Relevant documents consistently ranked first"
        elif mrr >= 0.75:
            return "Good - Relevant documents usually in top positions"
        elif mrr >= 0.60:
            return "Fair - Relevant documents often ranked lower"
        elif mrr >= 0.40:
            return "Poor - Relevant documents rarely ranked high"
        else:
            return "Very Poor - Relevant documents consistently ranked low"

