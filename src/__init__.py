"""
RAG Embedding Fine-Tuning System

A comprehensive system for fine-tuning embedding models to improve 
Retrieval-Augmented Generation (RAG) performance.
"""

__version__ = "1.0.0"
__author__ = "RAG Augmentation Team"

from src.dataset_generator import SyntheticDatasetGenerator
from src.fine_tuner import EmbeddingFineTuner
from src.evaluator import RAGEvaluator
from src.utils import load_corpus, save_results

__all__ = [
    "SyntheticDatasetGenerator",
    "EmbeddingFineTuner",
    "RAGEvaluator",
    "load_corpus",
    "save_results",
]

