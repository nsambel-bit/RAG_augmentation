"""
Unit tests for the evaluator module.
"""

import os
import tempfile
import pytest
from unittest.mock import Mock, patch, MagicMock
import pandas as pd

from src.evaluator import RAGEvaluator, EvaluationMetrics
from src.dataset_generator import SyntheticDatasetGenerator
from src.utils import create_sample_corpus


class TestEvaluationMetrics:
    """Tests for EvaluationMetrics helper class."""
    
    def test_calculate_improvement_positive(self):
        """Test calculating positive improvement."""
        improvement = EvaluationMetrics.calculate_improvement(0.80, 0.90)
        assert improvement == pytest.approx(12.5, rel=0.01)
    
    def test_calculate_improvement_negative(self):
        """Test calculating negative improvement (degradation)."""
        improvement = EvaluationMetrics.calculate_improvement(0.90, 0.80)
        assert improvement == pytest.approx(-11.11, rel=0.01)
    
    def test_calculate_improvement_zero_baseline(self):
        """Test improvement calculation with zero baseline."""
        improvement = EvaluationMetrics.calculate_improvement(0.0, 0.5)
        assert improvement == 0.0
    
    def test_interpret_hit_rate_excellent(self):
        """Test interpreting excellent hit rate."""
        interpretation = EvaluationMetrics.interpret_hit_rate(0.98)
        assert "Excellent" in interpretation
    
    def test_interpret_hit_rate_good(self):
        """Test interpreting good hit rate."""
        interpretation = EvaluationMetrics.interpret_hit_rate(0.87)
        assert "Good" in interpretation
    
    def test_interpret_hit_rate_fair(self):
        """Test interpreting fair hit rate."""
        interpretation = EvaluationMetrics.interpret_hit_rate(0.75)
        assert "Fair" in interpretation
    
    def test_interpret_hit_rate_poor(self):
        """Test interpreting poor hit rate."""
        interpretation = EvaluationMetrics.interpret_hit_rate(0.55)
        assert "Poor" in interpretation
    
    def test_interpret_hit_rate_very_poor(self):
        """Test interpreting very poor hit rate."""
        interpretation = EvaluationMetrics.interpret_hit_rate(0.30)
        assert "Very Poor" in interpretation
    
    def test_interpret_mrr_excellent(self):
        """Test interpreting excellent MRR."""
        interpretation = EvaluationMetrics.interpret_mrr(0.95)
        assert "Excellent" in interpretation
    
    def test_interpret_mrr_good(self):
        """Test interpreting good MRR."""
        interpretation = EvaluationMetrics.interpret_mrr(0.80)
        assert "Good" in interpretation
    
    def test_interpret_mrr_fair(self):
        """Test interpreting fair MRR."""
        interpretation = EvaluationMetrics.interpret_mrr(0.65)
        assert "Fair" in interpretation


class TestRAGEvaluator:
    """Tests for RAGEvaluator class."""
    
    @pytest.fixture
    def corpus_file(self):
        """Create a temporary corpus file."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
            f.write("The Andromeda Galaxy is 2.5 million light-years away. "
                   "Black holes are regions where gravity is extremely strong.")
            temp_path = f.name
        
        yield temp_path
        
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    
    @pytest.fixture
    def mock_dataset(self):
        """Create a mock QA dataset."""
        dataset = Mock()
        dataset.queries = {
            "query_0": "What is Andromeda?",
            "query_1": "What are black holes?"
        }
        dataset.corpus = {"doc_0": "Test content about galaxies and black holes"}
        dataset.relevant_docs = {"query_0": ["doc_0"], "query_1": ["doc_0"]}
        return dataset
    
    def test_init_success(self, corpus_file):
        """Test successful initialization."""
        evaluator = RAGEvaluator(
            corpus_path=corpus_file,
            similarity_top_k=5
        )
        
        assert evaluator.corpus_path == corpus_file
        assert evaluator.similarity_top_k == 5
        assert len(evaluator.corpus_content) > 0
    
    def test_init_file_not_found(self):
        """Test initialization with non-existent corpus."""
        with pytest.raises(FileNotFoundError):
            RAGEvaluator(corpus_path="nonexistent.txt")
    
    def test_load_documents(self, corpus_file):
        """Test loading documents from corpus."""
        evaluator = RAGEvaluator(corpus_path=corpus_file)
        documents = evaluator._load_documents()
        
        assert len(documents) > 0
        assert hasattr(documents[0], 'text')
    
    @patch('src.evaluator.VectorStoreIndex')
    @patch('src.evaluator.HuggingFaceEmbedding')
    def test_evaluate_model_success(self, mock_hf_class, mock_index_class, corpus_file, mock_dataset):
        """Test successful model evaluation."""
        # Mock the embedding model
        mock_embed = Mock()
        mock_hf_class.return_value = mock_embed
        
        # Mock the index and retriever
        mock_index = Mock()
        mock_retriever = Mock()
        mock_index.as_retriever.return_value = mock_retriever
        mock_index_class.from_documents.return_value = mock_index
        
        # Mock the evaluator results
        mock_eval_results = Mock()
        mock_eval_results.get_average_results.return_value = {
            'hit_rate': 0.85,
            'mrr': 0.63
        }
        
        with patch('src.evaluator.RetrieverEvaluator') as mock_eval_class:
            mock_evaluator_instance = Mock()
            mock_evaluator_instance.evaluate_dataset.return_value = mock_eval_results
            mock_eval_class.return_value = mock_evaluator_instance
            
            evaluator = RAGEvaluator(corpus_path=corpus_file)
            metrics = evaluator.evaluate_model(
                embed_model=mock_embed,
                qa_dataset=mock_dataset,
                model_name="Test Model",
                show_progress=False
            )
            
            assert 'hit_rate' in metrics
            assert 'mrr' in metrics
            assert metrics['hit_rate'] == 0.85
            assert metrics['mrr'] == 0.63
    
    @patch('src.evaluator.VectorStoreIndex')
    @patch('src.evaluator.HuggingFaceEmbedding')
    @patch('src.evaluator.RetrieverEvaluator')
    def test_compare_models(self, mock_eval_class, mock_hf_class, mock_index_class, 
                           corpus_file, mock_dataset):
        """Test comparing baseline and fine-tuned models."""
        # Mock embeddings
        mock_embed = Mock()
        mock_hf_class.return_value = mock_embed
        
        # Mock index
        mock_index = Mock()
        mock_retriever = Mock()
        mock_index.as_retriever.return_value = mock_retriever
        mock_index_class.from_documents.return_value = mock_index
        
        # Mock evaluation results
        mock_eval_results = Mock()
        mock_eval_results.get_average_results.side_effect = [
            {'hit_rate': 0.80, 'mrr': 0.60},  # Baseline
            {'hit_rate': 0.95, 'mrr': 0.85}   # Fine-tuned
        ]
        
        mock_evaluator_instance = Mock()
        mock_evaluator_instance.evaluate_dataset.return_value = mock_eval_results
        mock_eval_class.return_value = mock_evaluator_instance
        
        with tempfile.TemporaryDirectory() as temp_dir:
            results_path = os.path.join(temp_dir, "results.csv")
            
            evaluator = RAGEvaluator(corpus_path=corpus_file)
            results_df = evaluator.compare_models(
                base_model="BAAI/bge-small-en-v1.5",
                finetuned_model="./finetuned_model",
                qa_dataset=mock_dataset,
                output_csv=results_path,
                show_progress=False
            )
            
            assert isinstance(results_df, pd.DataFrame)
            assert 'Metric' in results_df.columns
            assert 'Baseline Model' in results_df.columns
            assert 'Fine-Tuned Model' in results_df.columns
            assert 'Improvement' in results_df.columns
            assert os.path.exists(results_path)
    
    @patch('src.evaluator.VectorStoreIndex')
    @patch('src.evaluator.HuggingFaceEmbedding')
    @patch('src.evaluator.RetrieverEvaluator')
    def test_evaluate_baseline_only(self, mock_eval_class, mock_hf_class, 
                                    mock_index_class, corpus_file, mock_dataset):
        """Test evaluating baseline model only."""
        # Mock embeddings
        mock_embed = Mock()
        mock_hf_class.return_value = mock_embed
        
        # Mock index
        mock_index = Mock()
        mock_retriever = Mock()
        mock_index.as_retriever.return_value = mock_retriever
        mock_index_class.from_documents.return_value = mock_index
        
        # Mock evaluation results
        mock_eval_results = Mock()
        mock_eval_results.get_average_results.return_value = {
            'hit_rate': 0.80,
            'mrr': 0.60
        }
        
        mock_evaluator_instance = Mock()
        mock_evaluator_instance.evaluate_dataset.return_value = mock_eval_results
        mock_eval_class.return_value = mock_evaluator_instance
        
        evaluator = RAGEvaluator(corpus_path=corpus_file)
        results_df = evaluator.evaluate_baseline_only(
            base_model="BAAI/bge-small-en-v1.5",
            qa_dataset=mock_dataset,
            show_progress=False
        )
        
        assert isinstance(results_df, pd.DataFrame)
        assert 'Metric' in results_df.columns
        assert 'Baseline Model' in results_df.columns
        assert len(results_df) == 2  # Hit Rate and MRR
    
    @patch('src.evaluator.VectorStoreIndex')
    @patch('src.evaluator.HuggingFaceEmbedding')
    @patch('src.evaluator.RetrieverEvaluator')
    def test_quick_evaluate(self, mock_eval_class, mock_hf_class, 
                           mock_index_class, corpus_file, mock_dataset):
        """Test quick evaluation."""
        # Setup mocks
        mock_embed = Mock()
        mock_hf_class.return_value = mock_embed
        
        mock_index = Mock()
        mock_retriever = Mock()
        mock_index.as_retriever.return_value = mock_retriever
        mock_index_class.from_documents.return_value = mock_index
        
        mock_eval_results = Mock()
        mock_eval_results.get_average_results.return_value = {
            'hit_rate': 0.90,
            'mrr': 0.75
        }
        
        mock_evaluator_instance = Mock()
        mock_evaluator_instance.evaluate_dataset.return_value = mock_eval_results
        mock_eval_class.return_value = mock_evaluator_instance
        
        evaluator = RAGEvaluator(corpus_path=corpus_file)
        hit_rate, mrr = evaluator.quick_evaluate(
            model_path="BAAI/bge-small-en-v1.5",
            qa_dataset=mock_dataset,
            is_finetuned=False
        )
        
        assert hit_rate == 0.90
        assert mrr == 0.75


class TestEvaluatorIntegration:
    """Integration tests for evaluator."""
    
    def test_full_workflow_with_mock(self):
        """Test complete evaluation workflow with mocked components."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create corpus
            corpus_path = os.path.join(temp_dir, "corpus.txt")
            create_sample_corpus(corpus_path)
            
            # Create dataset
            generator = SyntheticDatasetGenerator(
                corpus_path=corpus_path,
                embed_model="BAAI/bge-small-en-v1.5"
            )
            dataset = generator.create_sample_dataset()
            
            # Initialize evaluator
            evaluator = RAGEvaluator(corpus_path=corpus_path)
            
            # Verify initialization
            assert evaluator.corpus_path == corpus_path
            assert len(evaluator.corpus_content) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

