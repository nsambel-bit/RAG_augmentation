"""
Unit tests for the fine-tuner module.
"""

import os
import tempfile
import pytest
from unittest.mock import Mock, patch, MagicMock

from src.fine_tuner import EmbeddingFineTuner, FineTuningConfig
from src.dataset_generator import SyntheticDatasetGenerator
from src.utils import create_sample_corpus


class TestFineTuningConfig:
    """Tests for FineTuningConfig class."""
    
    def test_init_default(self):
        """Test default configuration."""
        config = FineTuningConfig()
        assert config.epochs == 2
        assert config.batch_size == 8
        assert config.learning_rate == 2e-5
    
    def test_init_custom(self):
        """Test custom configuration."""
        config = FineTuningConfig(
            epochs=5,
            batch_size=16,
            learning_rate=1e-5
        )
        assert config.epochs == 5
        assert config.batch_size == 16
        assert config.learning_rate == 1e-5
    
    def test_to_dict(self):
        """Test converting configuration to dictionary."""
        config = FineTuningConfig()
        config_dict = config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert 'epochs' in config_dict
        assert 'batch_size' in config_dict
        assert config_dict['epochs'] == 2
    
    def test_quick_config(self):
        """Test quick configuration preset."""
        config = FineTuningConfig.quick_config()
        assert config.epochs == 2
        assert config.batch_size == 8
    
    def test_standard_config(self):
        """Test standard configuration preset."""
        config = FineTuningConfig.standard_config()
        assert config.epochs == 5
        assert config.batch_size == 16
    
    def test_thorough_config(self):
        """Test thorough configuration preset."""
        config = FineTuningConfig.thorough_config()
        assert config.epochs == 10
        assert config.batch_size == 16
        assert config.warmup_steps == 200


class TestEmbeddingFineTuner:
    """Tests for EmbeddingFineTuner class."""
    
    @pytest.fixture
    def mock_dataset(self):
        """Create a mock QA dataset."""
        dataset = Mock()
        dataset.queries = {
            "query_0": "What is Andromeda?",
            "query_1": "When will collision happen?"
        }
        dataset.corpus = {"doc_0": "Test content"}
        dataset.relevant_docs = {"query_0": ["doc_0"], "query_1": ["doc_0"]}
        return dataset
    
    def test_init(self):
        """Test initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "finetuned_model")
            tuner = EmbeddingFineTuner(
                base_model="BAAI/bge-small-en-v1.5",
                output_path=output_path
            )
            
            assert tuner.base_model == "BAAI/bge-small-en-v1.5"
            assert tuner.output_path == output_path
            assert os.path.exists(output_path)
    
    def test_get_training_info(self):
        """Test getting training information."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "finetuned_model")
            tuner = EmbeddingFineTuner(
                base_model="BAAI/bge-small-en-v1.5",
                output_path=output_path
            )
            
            info = tuner.get_training_info()
            assert isinstance(info, dict)
            assert 'base_model' in info
            assert 'output_path' in info
            assert 'model_exists' in info
            assert info['base_model'] == "BAAI/bge-small-en-v1.5"
    
    def test_finetune_with_empty_dataset(self):
        """Test fine-tuning with empty dataset."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "finetuned_model")
            tuner = EmbeddingFineTuner(
                base_model="BAAI/bge-small-en-v1.5",
                output_path=output_path
            )
            
            empty_dataset = Mock()
            empty_dataset.queries = {}
            
            with pytest.raises(ValueError, match="Dataset is empty"):
                tuner.finetune(empty_dataset)
    
    def test_load_finetuned_model_not_exists(self):
        """Test loading non-existent fine-tuned model."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "nonexistent_model")
            tuner = EmbeddingFineTuner(
                base_model="BAAI/bge-small-en-v1.5",
                output_path=output_path
            )
            
            with pytest.raises(FileNotFoundError):
                tuner.load_finetuned_model()
    
    @patch('src.fine_tuner.SentenceTransformersFinetuneEngine')
    def test_finetune_success(self, mock_engine_class, mock_dataset):
        """Test successful fine-tuning."""
        # Mock the fine-tuning engine
        mock_engine = Mock()
        mock_engine_class.return_value = mock_engine
        
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "finetuned_model")
            tuner = EmbeddingFineTuner(
                base_model="BAAI/bge-small-en-v1.5",
                output_path=output_path
            )
            
            # Run fine-tuning
            tuner.finetune(
                qa_dataset=mock_dataset,
                epochs=1,
                batch_size=4
            )
            
            # Verify engine was called
            mock_engine_class.assert_called_once()
            mock_engine.finetune.assert_called_once()
    
    @patch('src.fine_tuner.HuggingFaceEmbedding')
    @patch('src.fine_tuner.SentenceTransformersFinetuneEngine')
    def test_quick_finetune(self, mock_engine_class, mock_hf_class, mock_dataset):
        """Test quick fine-tune convenience method."""
        # Mock the fine-tuning engine
        mock_engine = Mock()
        mock_engine_class.return_value = mock_engine
        
        # Mock the embedding model
        mock_embed = Mock()
        mock_hf_class.return_value = mock_embed
        
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "finetuned_model")
            
            # Create a dummy model file to pass validation
            os.makedirs(output_path, exist_ok=True)
            with open(os.path.join(output_path, "config.json"), 'w') as f:
                f.write("{}")
            
            result = EmbeddingFineTuner.quick_finetune(
                qa_dataset=mock_dataset,
                base_model="BAAI/bge-small-en-v1.5",
                output_path=output_path,
                epochs=1
            )
            
            assert result is not None
            mock_engine.finetune.assert_called_once()


class TestFineTunerIntegration:
    """Integration tests for fine-tuner."""
    
    @pytest.mark.slow
    def test_full_workflow_with_mock(self):
        """Test complete workflow with mocked training."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create corpus and dataset
            corpus_path = os.path.join(temp_dir, "corpus.txt")
            create_sample_corpus(corpus_path)
            
            generator = SyntheticDatasetGenerator(
                corpus_path=corpus_path,
                embed_model="BAAI/bge-small-en-v1.5"
            )
            dataset = generator.create_sample_dataset()
            
            # Initialize tuner
            output_path = os.path.join(temp_dir, "finetuned_model")
            tuner = EmbeddingFineTuner(
                base_model="BAAI/bge-small-en-v1.5",
                output_path=output_path
            )
            
            # Verify initialization
            info = tuner.get_training_info()
            assert info['base_model'] == "BAAI/bge-small-en-v1.5"
            assert os.path.exists(output_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

