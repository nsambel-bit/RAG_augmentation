"""
Unit tests for utility functions.
"""

import os
import tempfile
import pytest
import pandas as pd
from pathlib import Path

from src.utils import (
    load_corpus,
    save_results,
    save_dataset,
    load_dataset_from_json,
    ensure_directory_exists,
    format_metrics,
    validate_model_path,
    create_sample_corpus
)


class TestLoadCorpus:
    """Tests for load_corpus function."""
    
    def test_load_corpus_success(self):
        """Test loading a valid corpus file."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
            f.write("Test corpus content")
            temp_path = f.name
        
        try:
            corpus = load_corpus(temp_path)
            assert corpus == "Test corpus content"
        finally:
            os.unlink(temp_path)
    
    def test_load_corpus_file_not_found(self):
        """Test loading non-existent corpus file."""
        with pytest.raises(FileNotFoundError):
            load_corpus("nonexistent_file.txt")
    
    def test_load_corpus_empty_file(self):
        """Test loading empty corpus file."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
            f.write("")
            temp_path = f.name
        
        try:
            with pytest.raises(ValueError, match="Corpus file is empty"):
                load_corpus(temp_path)
        finally:
            os.unlink(temp_path)


class TestSaveResults:
    """Tests for save_results function."""
    
    def test_save_results_success(self):
        """Test saving results to CSV."""
        df = pd.DataFrame({
            'Metric': ['Hit Rate', 'MRR'],
            'Value': [0.85, 0.63]
        })
        
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "results.csv")
            save_results(df, output_path)
            
            assert os.path.exists(output_path)
            loaded_df = pd.read_csv(output_path)
            assert loaded_df.equals(df)
    
    def test_save_results_creates_directory(self):
        """Test that save_results creates parent directories."""
        df = pd.DataFrame({'A': [1, 2]})
        
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "subdir", "results.csv")
            save_results(df, output_path)
            
            assert os.path.exists(output_path)


class TestSaveLoadDataset:
    """Tests for dataset save/load functions."""
    
    def test_save_and_load_dataset(self):
        """Test saving and loading dataset."""
        # Mock dataset object
        class MockDataset:
            def __init__(self):
                self.corpus = {"doc_0": "Test content"}
                self.queries = {"query_0": "Test query"}
                self.relevant_docs = {"query_0": ["doc_0"]}
        
        dataset = MockDataset()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "dataset.json")
            save_dataset(dataset, output_path)
            
            loaded = load_dataset_from_json(output_path)
            assert loaded["corpus"] == dataset.corpus
            assert loaded["queries"] == dataset.queries
            assert loaded["relevant_docs"] == dataset.relevant_docs
    
    def test_load_dataset_file_not_found(self):
        """Test loading non-existent dataset."""
        with pytest.raises(FileNotFoundError):
            load_dataset_from_json("nonexistent.json")


class TestEnsureDirectoryExists:
    """Tests for ensure_directory_exists function."""
    
    def test_create_new_directory(self):
        """Test creating a new directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            new_dir = os.path.join(temp_dir, "new_subdir")
            ensure_directory_exists(new_dir)
            assert os.path.exists(new_dir)
            assert os.path.isdir(new_dir)
    
    def test_existing_directory(self):
        """Test with existing directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Should not raise error
            ensure_directory_exists(temp_dir)
            assert os.path.exists(temp_dir)


class TestFormatMetrics:
    """Tests for format_metrics function."""
    
    def test_format_metrics_basic(self):
        """Test formatting metrics dictionary."""
        metrics = {
            'hit_rate': 0.8500,
            'mrr': 0.6250
        }
        
        formatted = format_metrics(metrics)
        assert 'hit_rate' in formatted
        assert 'mrr' in formatted
        assert '0.8500' in formatted
        assert '0.6250' in formatted
    
    def test_format_metrics_empty(self):
        """Test formatting empty metrics."""
        formatted = format_metrics({})
        assert 'Metrics:' in formatted


class TestValidateModelPath:
    """Tests for validate_model_path function."""
    
    def test_validate_nonexistent_path(self):
        """Test validation of non-existent path."""
        assert not validate_model_path("/nonexistent/path")
    
    def test_validate_empty_directory(self):
        """Test validation of empty directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            assert not validate_model_path(temp_dir)
    
    def test_validate_valid_model_path(self):
        """Test validation of valid model path."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a mock model file
            config_path = os.path.join(temp_dir, "config.json")
            with open(config_path, 'w') as f:
                f.write("{}")
            
            assert validate_model_path(temp_dir)


class TestCreateSampleCorpus:
    """Tests for create_sample_corpus function."""
    
    def test_create_sample_corpus_default(self):
        """Test creating sample corpus with default topic."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "corpus.txt")
            create_sample_corpus(output_path)
            
            assert os.path.exists(output_path)
            corpus = load_corpus(output_path)
            assert len(corpus) > 0
            assert "Andromeda" in corpus
    
    def test_create_sample_corpus_custom_topic(self):
        """Test creating sample corpus with custom topic."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "corpus.txt")
            create_sample_corpus(output_path, topic="technology")
            
            assert os.path.exists(output_path)
            corpus = load_corpus(output_path)
            assert "Artificial Intelligence" in corpus or "Cloud computing" in corpus


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

