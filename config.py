"""
Configuration file for RAG Fine-Tuning System.

This module provides centralized configuration management for the entire system.
Load from environment variables or use defaults.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()

# Base Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT

# Model Configuration
BASE_EMBED_MODEL = os.getenv("BASE_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
FINETUNED_MODEL_OUTPUT = os.getenv("FINETUNED_MODEL_OUTPUT", str(MODELS_DIR / "finetuned_bge"))

# Dataset Configuration
CORPUS_PATH = os.getenv("CORPUS_PATH", str(DATA_DIR / "sample_corpus.txt"))
DATASET_PATH = os.getenv("DATASET_PATH", str(OUTPUTS_DIR / "synthetic_qa_dataset.json"))
RESULTS_PATH = str(OUTPUTS_DIR / "retrieval_evaluation_comparison.csv")

# Training Configuration
EPOCHS = int(os.getenv("EPOCHS", "2"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "8"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "2e-5"))
WARMUP_STEPS = int(os.getenv("WARMUP_STEPS", "100"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "0.01"))

# Evaluation Configuration
SIMILARITY_TOP_K = int(os.getenv("SIMILARITY_TOP_K", "5"))
NUM_QUESTIONS = int(os.getenv("NUM_QUESTIONS", "10"))

# API Keys (Optional)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


class Config:
    """
    Configuration class for easy access to settings.
    """
    
    def __init__(self):
        self.base_embed_model = BASE_EMBED_MODEL
        self.finetuned_model_output = FINETUNED_MODEL_OUTPUT
        self.corpus_path = CORPUS_PATH
        self.dataset_path = DATASET_PATH
        self.results_path = RESULTS_PATH
        self.epochs = EPOCHS
        self.batch_size = BATCH_SIZE
        self.learning_rate = LEARNING_RATE
        self.warmup_steps = WARMUP_STEPS
        self.weight_decay = WEIGHT_DECAY
        self.similarity_top_k = SIMILARITY_TOP_K
        self.num_questions = NUM_QUESTIONS
        self.openai_api_key = OPENAI_API_KEY
        self.huggingface_token = HUGGINGFACE_TOKEN
    
    def to_dict(self):
        """Convert configuration to dictionary."""
        return {
            "base_embed_model": self.base_embed_model,
            "finetuned_model_output": self.finetuned_model_output,
            "corpus_path": self.corpus_path,
            "dataset_path": self.dataset_path,
            "results_path": self.results_path,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "warmup_steps": self.warmup_steps,
            "weight_decay": self.weight_decay,
            "similarity_top_k": self.similarity_top_k,
            "num_questions": self.num_questions,
        }
    
    def __repr__(self):
        """String representation of configuration."""
        config_str = "Configuration:\n"
        config_str += "-" * 50 + "\n"
        for key, value in self.to_dict().items():
            config_str += f"{key:25s}: {value}\n"
        config_str += "-" * 50
        return config_str


# Global configuration instance
config = Config()


if __name__ == "__main__":
    # Print configuration when run directly
    print(config)

