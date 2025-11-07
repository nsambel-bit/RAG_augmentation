"""
Utility functions for the RAG fine-tuning system.
"""

import os
import json
from typing import Dict, Any, List, Optional
import pandas as pd
from pathlib import Path


def load_corpus(corpus_path: str) -> str:
    """
    Load corpus text from a file.
    
    Args:
        corpus_path: Path to the corpus text file
        
    Returns:
        The corpus text as a string
        
    Raises:
        FileNotFoundError: If the corpus file doesn't exist
        IOError: If there's an error reading the file
    """
    if not os.path.exists(corpus_path):
        raise FileNotFoundError(f"Corpus file not found at: {corpus_path}")
    
    try:
        with open(corpus_path, 'r', encoding='utf-8') as f:
            corpus = f.read()
        
        if not corpus.strip():
            raise ValueError(f"Corpus file is empty: {corpus_path}")
            
        return corpus
    except Exception as e:
        raise IOError(f"Error reading corpus file: {e}")


def save_results(results: pd.DataFrame, output_path: str) -> None:
    """
    Save evaluation results to a CSV file.
    
    Args:
        results: DataFrame containing evaluation results
        output_path: Path where the CSV file should be saved
    """
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        
        results.to_csv(output_path, index=False)
        print(f"[OK] Results saved to: {output_path}")
    except Exception as e:
        raise IOError(f"Error saving results: {e}")


def save_dataset(dataset: Any, output_path: str) -> None:
    """
    Save a dataset to JSON format.
    
    Args:
        dataset: The dataset object (must have corpus, queries, relevant_docs)
        output_path: Path where the JSON file should be saved
    """
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        
        # Convert dataset to JSON-serializable format
        dataset_dict = {
            "corpus": dataset.corpus,
            "queries": dataset.queries,
            "relevant_docs": dataset.relevant_docs
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(dataset_dict, f, indent=4)
        
        print(f"[OK] Dataset saved to: {output_path}")
    except Exception as e:
        raise IOError(f"Error saving dataset: {e}")


def load_dataset_from_json(json_path: str) -> Dict[str, Any]:
    """
    Load a dataset from JSON format.
    
    Args:
        json_path: Path to the JSON dataset file
        
    Returns:
        Dictionary containing corpus, queries, and relevant_docs
        
    Raises:
        FileNotFoundError: If the JSON file doesn't exist
        json.JSONDecodeError: If the JSON is malformed
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Dataset file not found at: {json_path}")
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            dataset_dict = json.load(f)
        
        # Validate required keys
        required_keys = ["corpus", "queries", "relevant_docs"]
        for key in required_keys:
            if key not in dataset_dict:
                raise ValueError(f"Dataset missing required key: {key}")
        
        return dataset_dict
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(f"Error parsing JSON file: {e}", e.doc, e.pos)
    except Exception as e:
        raise IOError(f"Error loading dataset: {e}")


def ensure_directory_exists(directory: str) -> None:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        directory: Path to the directory
    """
    Path(directory).mkdir(parents=True, exist_ok=True)


def format_metrics(metrics: Dict[str, float]) -> str:
    """
    Format metrics dictionary into a readable string.
    
    Args:
        metrics: Dictionary containing metric names and values
        
    Returns:
        Formatted string representation of metrics
    """
    formatted = "\nMetrics:\n"
    formatted += "-" * 40 + "\n"
    for metric_name, value in metrics.items():
        formatted += f"{metric_name:30s}: {value:.4f}\n"
    formatted += "-" * 40 + "\n"
    return formatted


def validate_model_path(model_path: str) -> bool:
    """
    Validate that a model path exists and contains necessary files.
    
    Args:
        model_path: Path to the model directory
        
    Returns:
        True if valid, False otherwise
    """
    if not os.path.exists(model_path):
        return False
    
    # Check for common model files
    common_files = ["config.json", "pytorch_model.bin", "model.safetensors"]
    has_model_file = any(
        os.path.exists(os.path.join(model_path, f)) 
        for f in common_files
    )
    
    return has_model_file


def create_sample_corpus(output_path: str, topic: str = "astronomy") -> None:
    """
    Create a sample corpus file for testing.
    
    Args:
        output_path: Path where the corpus file should be saved
        topic: Topic for the sample corpus (default: astronomy)
    """
    sample_corpora = {
        "astronomy": """The Andromeda Galaxy is the closest large galaxy to the Milky Way, located about 2.5 million light-years away. It is the largest galaxy of the Local Group, which also contains the Triangulum Galaxy and about 50 smaller galaxies. Andromeda is on a collision course with the Milky Way, a galactic event expected to occur in about 4.5 billion years.

Black holes are regions of spacetime where gravity is so strong that nothing, not even light, can escape from them. They form when massive stars collapse at the end of their life cycles. Supermassive black holes, millions to billions of times the mass of the Sun, are found at the centers of most large galaxies, including our Milky Way.

The cosmic microwave background (CMB) is thermal radiation left over from the time of recombination in Big Bang cosmology. It is a faint glow of light that fills the universe, providing a snapshot of the universe when it was only 380,000 years old.""",
        
        "technology": """Artificial Intelligence refers to computer systems designed to perform tasks that typically require human intelligence. Machine learning, a subset of AI, enables systems to learn and improve from experience without being explicitly programmed.

Cloud computing delivers computing services over the internet, including servers, storage, databases, networking, and software. This model offers flexibility, scalability, and cost-efficiency for businesses of all sizes.

Blockchain technology is a decentralized ledger system that records transactions across multiple computers. It provides transparency, security, and immutability, making it valuable for various applications beyond cryptocurrency."""
    }
    
    corpus = sample_corpora.get(topic, sample_corpora["astronomy"])
    
    ensure_directory_exists(os.path.dirname(output_path) if os.path.dirname(output_path) else ".")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(corpus)
    
    print(f"[OK] Sample corpus created at: {output_path}")

