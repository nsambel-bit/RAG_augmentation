"""
Embedding Model Fine-Tuner for RAG Systems.

This module provides functionality to fine-tune open-source embedding models
using synthetic QA datasets to improve retrieval performance.
"""

import os
from typing import Optional, Dict, Any
from llama_index.core.evaluation import EmbeddingQAFinetuneDataset
try:
    from llama_index.finetuning import SentenceTransformersFinetuneEngine
except ImportError:
    from llama_index.core.finetuning import SentenceTransformersFinetuneEngine
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from src.utils import ensure_directory_exists, validate_model_path


class EmbeddingFineTuner:
    """
    Fine-tunes embedding models using synthetic QA datasets.
    """
    
    def __init__(
        self,
        base_model: str = "BAAI/bge-small-en-v1.5",
        output_path: str = "./finetuned_bge"
    ):
        """
        Initialize the fine-tuner.
        
        Args:
            base_model: Name or path of the base embedding model
            output_path: Directory where the fine-tuned model will be saved
        """
        self.base_model = base_model
        self.output_path = output_path
        self.finetune_engine = None
        
        # Ensure output directory exists
        ensure_directory_exists(output_path)
        
        print(f"Initialized EmbeddingFineTuner")
        print(f"  Base model: {base_model}")
        print(f"  Output path: {output_path}")
    
    def finetune(
        self,
        qa_dataset: EmbeddingQAFinetuneDataset,
        epochs: int = 2,
        batch_size: int = 8,
        warmup_steps: int = 100,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        show_progress_bar: bool = True
    ) -> None:
        """
        Fine-tune the embedding model on the QA dataset.
        
        Args:
            qa_dataset: The QA dataset to train on
            epochs: Number of training epochs
            batch_size: Training batch size
            warmup_steps: Number of warmup steps for learning rate scheduler
            learning_rate: Learning rate for optimization
            weight_decay: Weight decay for regularization
            show_progress_bar: Whether to show training progress
            
        Raises:
            ValueError: If the dataset is empty or invalid
            RuntimeError: If fine-tuning fails
        """
        # Validate dataset
        if not qa_dataset or len(qa_dataset.queries) == 0:
            raise ValueError("Dataset is empty or invalid")
        
        print(f"\n{'='*60}")
        print(f"Starting Fine-Tuning")
        print(f"{'='*60}")
        print(f"Base Model: {self.base_model}")
        print(f"Dataset Size: {len(qa_dataset.queries)} queries")
        print(f"Epochs: {epochs}")
        print(f"Batch Size: {batch_size}")
        print(f"Learning Rate: {learning_rate}")
        print(f"{'='*60}\n")
        
        try:
            # Initialize fine-tuning engine
            self.finetune_engine = SentenceTransformersFinetuneEngine(
                qa_dataset,
                model_id=self.base_model,
                model_output_path=self.output_path,
                epochs=epochs,
                batch_size=batch_size,
                warmup_steps=warmup_steps,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                show_progress_bar=show_progress_bar
            )
            
            # Run fine-tuning
            print("Training in progress...")
            self.finetune_engine.finetune()
            
            print(f"\n{'='*60}")
            print(f"[OK] Fine-tuning complete!")
            print(f"[OK] Model saved to: {self.output_path}")
            print(f"{'='*60}\n")
            
        except Exception as e:
            raise RuntimeError(f"Error during fine-tuning: {e}")
    
    def load_finetuned_model(self) -> HuggingFaceEmbedding:
        """
        Load the fine-tuned embedding model.
        
        Returns:
            HuggingFaceEmbedding instance of the fine-tuned model
            
        Raises:
            FileNotFoundError: If the fine-tuned model doesn't exist
        """
        if not os.path.exists(self.output_path):
            raise FileNotFoundError(
                f"Fine-tuned model not found at: {self.output_path}. "
                "Please run finetune() first."
            )
        
        if not validate_model_path(self.output_path):
            raise FileNotFoundError(
                f"Model files not found in: {self.output_path}. "
                "The fine-tuning may not have completed successfully."
            )
        
        print(f"Loading fine-tuned model from: {self.output_path}")
        return HuggingFaceEmbedding(model_name=self.output_path)
    
    def get_training_info(self) -> Dict[str, Any]:
        """
        Get information about the training configuration.
        
        Returns:
            Dictionary containing training configuration details
        """
        return {
            "base_model": self.base_model,
            "output_path": self.output_path,
            "model_exists": os.path.exists(self.output_path),
            "is_valid_model": validate_model_path(self.output_path) if os.path.exists(self.output_path) else False
        }
    
    @staticmethod
    def quick_finetune(
        qa_dataset: EmbeddingQAFinetuneDataset,
        base_model: str = "BAAI/bge-small-en-v1.5",
        output_path: str = "./finetuned_bge",
        epochs: int = 2
    ) -> HuggingFaceEmbedding:
        """
        Convenience method to quickly fine-tune and load a model.
        
        Args:
            qa_dataset: The QA dataset to train on
            base_model: Name or path of the base embedding model
            output_path: Directory where the fine-tuned model will be saved
            epochs: Number of training epochs
            
        Returns:
            HuggingFaceEmbedding instance of the fine-tuned model
        """
        tuner = EmbeddingFineTuner(base_model=base_model, output_path=output_path)
        tuner.finetune(qa_dataset, epochs=epochs)
        return tuner.load_finetuned_model()


class FineTuningConfig:
    """
    Configuration class for fine-tuning parameters.
    """
    
    def __init__(
        self,
        epochs: int = 2,
        batch_size: int = 8,
        warmup_steps: int = 100,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        evaluation_steps: int = 50,
        save_steps: int = 100
    ):
        """
        Initialize fine-tuning configuration.
        
        Args:
            epochs: Number of training epochs
            batch_size: Training batch size
            warmup_steps: Number of warmup steps
            learning_rate: Learning rate
            weight_decay: Weight decay for regularization
            evaluation_steps: Steps between evaluations
            save_steps: Steps between model saves
        """
        self.epochs = epochs
        self.batch_size = batch_size
        self.warmup_steps = warmup_steps
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.evaluation_steps = evaluation_steps
        self.save_steps = save_steps
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "warmup_steps": self.warmup_steps,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "evaluation_steps": self.evaluation_steps,
            "save_steps": self.save_steps
        }
    
    @classmethod
    def quick_config(cls) -> "FineTuningConfig":
        """Quick configuration for fast testing (2 epochs)."""
        return cls(epochs=2, batch_size=8)
    
    @classmethod
    def standard_config(cls) -> "FineTuningConfig":
        """Standard configuration for normal training (5 epochs)."""
        return cls(epochs=5, batch_size=16)
    
    @classmethod
    def thorough_config(cls) -> "FineTuningConfig":
        """Thorough configuration for best results (10 epochs)."""
        return cls(epochs=10, batch_size=16, warmup_steps=200)

