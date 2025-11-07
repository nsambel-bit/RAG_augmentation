"""
Unit tests for the dataset generator module.
"""

import os
import tempfile
import pytest
from unittest.mock import Mock, patch

from src.dataset_generator import SyntheticDatasetGenerator
from src.utils import create_sample_corpus


class TestSyntheticDatasetGenerator:
    """Tests for SyntheticDatasetGenerator class."""
    
    @pytest.fixture
    def corpus_file(self):
        """Create a temporary corpus file for testing."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
            f.write("The Andromeda Galaxy is 2.5 million light-years away. "
                   "It will collide with the Milky Way in 4.5 billion years.")
            temp_path = f.name
        
        yield temp_path
        
        # Cleanup
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    
    def test_init_success(self, corpus_file):
        """Test successful initialization."""
        generator = SyntheticDatasetGenerator(
            corpus_path=corpus_file,
            embed_model="BAAI/bge-small-en-v1.5"
        )
        
        assert generator.corpus_path == corpus_file
        assert generator.embed_model_name == "BAAI/bge-small-en-v1.5"
        assert len(generator.corpus_content) > 0
    
    def test_init_file_not_found(self):
        """Test initialization with non-existent corpus."""
        with pytest.raises(FileNotFoundError):
            SyntheticDatasetGenerator(
                corpus_path="nonexistent.txt",
                embed_model="BAAI/bge-small-en-v1.5"
            )
    
    def test_load_documents(self, corpus_file):
        """Test loading documents from corpus."""
        generator = SyntheticDatasetGenerator(
            corpus_path=corpus_file,
            embed_model="BAAI/bge-small-en-v1.5"
        )
        
        documents = generator._load_documents()
        assert len(documents) > 0
        assert hasattr(documents[0], 'text')
    
    def test_generate_from_custom_data(self, corpus_file):
        """Test generating dataset from custom data."""
        generator = SyntheticDatasetGenerator(
            corpus_path=corpus_file,
            embed_model="BAAI/bge-small-en-v1.5"
        )
        
        queries = ["What is Andromeda?", "When will the collision happen?"]
        corpus_dict = {"doc_0": "Test content"}
        relevant_doc_ids = [["doc_0"], ["doc_0"]]
        
        dataset = generator.generate_from_custom_data(
            queries=queries,
            relevant_doc_ids=relevant_doc_ids,
            corpus_dict=corpus_dict
        )
        
        assert len(dataset.queries) == 2
        assert len(dataset.corpus) == 1
        assert len(dataset.relevant_docs) == 2
    
    def test_generate_from_custom_data_mismatched_lengths(self, corpus_file):
        """Test error when queries and relevant_docs have different lengths."""
        generator = SyntheticDatasetGenerator(
            corpus_path=corpus_file,
            embed_model="BAAI/bge-small-en-v1.5"
        )
        
        queries = ["Query 1", "Query 2"]
        relevant_doc_ids = [["doc_0"]]  # Only one entry
        corpus_dict = {"doc_0": "Test"}
        
        with pytest.raises(ValueError, match="Number of queries must match"):
            generator.generate_from_custom_data(
                queries=queries,
                relevant_doc_ids=relevant_doc_ids,
                corpus_dict=corpus_dict
            )
    
    def test_create_sample_dataset(self, corpus_file):
        """Test creating a sample dataset."""
        generator = SyntheticDatasetGenerator(
            corpus_path=corpus_file,
            embed_model="BAAI/bge-small-en-v1.5"
        )
        
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "sample_dataset.json")
            dataset = generator.create_sample_dataset(output_path=output_path)
            
            assert len(dataset.queries) > 0
            assert len(dataset.corpus) > 0
            assert os.path.exists(output_path)
    
    def test_from_json(self, corpus_file):
        """Test loading dataset from JSON."""
        generator = SyntheticDatasetGenerator(
            corpus_path=corpus_file,
            embed_model="BAAI/bge-small-en-v1.5"
        )
        
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "dataset.json")
            
            # Create and save a dataset
            queries = ["Test query"]
            corpus_dict = {"doc_0": "Test content"}
            relevant_doc_ids = [["doc_0"]]
            
            generator.generate_from_custom_data(
                queries=queries,
                relevant_doc_ids=relevant_doc_ids,
                corpus_dict=corpus_dict,
                output_path=output_path
            )
            
            # Load it back
            loaded_dataset = SyntheticDatasetGenerator.from_json(output_path)
            assert len(loaded_dataset.queries) == 1
            assert len(loaded_dataset.corpus) == 1


class TestDatasetGeneratorIntegration:
    """Integration tests for dataset generator."""
    
    def test_full_workflow(self):
        """Test complete workflow from corpus to dataset."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create corpus
            corpus_path = os.path.join(temp_dir, "corpus.txt")
            create_sample_corpus(corpus_path, topic="astronomy")
            
            # Initialize generator
            generator = SyntheticDatasetGenerator(
                corpus_path=corpus_path,
                embed_model="BAAI/bge-small-en-v1.5"
            )
            
            # Create dataset
            dataset_path = os.path.join(temp_dir, "dataset.json")
            dataset = generator.create_sample_dataset(output_path=dataset_path)
            
            # Verify
            assert len(dataset.queries) > 0
            assert len(dataset.corpus) > 0
            assert os.path.exists(dataset_path)
            
            # Load and verify
            loaded = SyntheticDatasetGenerator.from_json(dataset_path)
            assert len(loaded.queries) == len(dataset.queries)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

