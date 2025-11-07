"""
Synthetic QA Dataset Generator for RAG Fine-Tuning.

This module provides functionality to generate synthetic question-answer pairs
from a corpus using LlamaIndex's dataset generation capabilities.
"""

import os
from typing import Optional, List, Dict, Any
from llama_index.core import SimpleDirectoryReader, Document
try:
    from llama_index.core.evaluation import generate_qa_embedding_pairs
except ImportError:
    generate_qa_embedding_pairs = None
from llama_index.core.evaluation import EmbeddingQAFinetuneDataset
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
try:
    from llama_index.llms.openai import OpenAI
except ImportError:
    OpenAI = None
import tempfile

from src.utils import load_corpus, save_dataset, ensure_directory_exists


class SyntheticDatasetGenerator:
    """
    Generates synthetic question-answer pairs from a corpus for embedding fine-tuning.
    """
    
    def __init__(
        self,
        corpus_path: str,
        embed_model: str = "BAAI/bge-small-en-v1.5",
        llm_model: Optional[str] = None
    ):
        """
        Initialize the dataset generator.
        
        Args:
            corpus_path: Path to the corpus text file
            embed_model: Name of the embedding model to use
            llm_model: Name of the LLM model to use for generation (optional)
        """
        self.corpus_path = corpus_path
        self.embed_model_name = embed_model
        self.llm_model = llm_model
        
        # Validate corpus exists
        if not os.path.exists(corpus_path):
            raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
        
        # Load corpus content
        self.corpus_content = load_corpus(corpus_path)
        
        # Initialize embedding model
        print(f"Initializing embedding model: {embed_model}")
        self.embed_model = HuggingFaceEmbedding(model_name=embed_model)
        
        # Initialize LLM if specified
        self.llm = None
        if llm_model:
            print(f"Initializing LLM: {llm_model}")
            self.llm = OpenAI(model=llm_model)
    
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
            
            # Load documents
            reader = SimpleDirectoryReader(input_files=[temp_file])
            documents = reader.load_data()
        
        print(f"Loaded {len(documents)} document(s) from corpus")
        return documents
    
    def generate_dataset(
        self,
        num_questions: int = 10,
        output_path: Optional[str] = None
    ) -> EmbeddingQAFinetuneDataset:
        """
        Generate synthetic QA dataset from the corpus.
        
        Args:
            num_questions: Number of question-answer pairs to generate
            output_path: Optional path to save the dataset JSON
            
        Returns:
            EmbeddingQAFinetuneDataset object
        """
        print(f"\nGenerating {num_questions} synthetic QA pairs...")
        
        # Load documents
        documents = self._load_documents()
        
        # Generate QA pairs
        try:
            qa_dataset = generate_qa_embedding_pairs(
                llm=self.llm,
                nodes=documents,
                num_questions_per_chunk=max(1, num_questions // len(documents))
            )
            
            print(f"[OK] Generated {len(qa_dataset.queries)} queries")
            print(f"[OK] Created {len(qa_dataset.corpus)} corpus entries")
            
            # Save dataset if output path provided
            if output_path:
                save_dataset(qa_dataset, output_path)
            
            return qa_dataset
            
        except Exception as e:
            raise RuntimeError(f"Error generating QA dataset: {e}")
    
    def generate_from_custom_data(
        self,
        queries: List[str],
        relevant_doc_ids: List[List[str]],
        corpus_dict: Dict[str, str],
        output_path: Optional[str] = None
    ) -> EmbeddingQAFinetuneDataset:
        """
        Create a dataset from custom queries and corpus.
        
        Args:
            queries: List of query strings
            relevant_doc_ids: List of lists containing relevant doc IDs for each query
            corpus_dict: Dictionary mapping doc IDs to text content
            output_path: Optional path to save the dataset
            
        Returns:
            EmbeddingQAFinetuneDataset object
        """
        if len(queries) != len(relevant_doc_ids):
            raise ValueError("Number of queries must match number of relevant_doc_ids lists")
        
        # Create queries dict
        queries_dict = {f"query_{i}": q for i, q in enumerate(queries)}
        
        # Create relevant_docs dict
        relevant_docs_dict = {f"query_{i}": ids for i, ids in enumerate(relevant_doc_ids)}
        
        # Create dataset
        qa_dataset = EmbeddingQAFinetuneDataset(
            queries=queries_dict,
            corpus=corpus_dict,
            relevant_docs=relevant_docs_dict
        )
        
        print(f"[OK] Created dataset with {len(queries)} queries")
        
        # Save if output path provided
        if output_path:
            save_dataset(qa_dataset, output_path)
        
        return qa_dataset
    
    @staticmethod
    def from_json(json_path: str) -> EmbeddingQAFinetuneDataset:
        """
        Load a dataset from a JSON file.
        
        Args:
            json_path: Path to the JSON dataset file
            
        Returns:
            EmbeddingQAFinetuneDataset object
        """
        try:
            return EmbeddingQAFinetuneDataset.from_json(json_path)
        except Exception as e:
            raise RuntimeError(f"Error loading dataset from JSON: {e}")
    
    def create_sample_dataset(self, output_path: str = "synthetic_qa_dataset.json") -> EmbeddingQAFinetuneDataset:
        """
        Create a sample dataset for testing purposes.
        
        Note: This creates a simple dataset where all queries point to one document.
        The document ID will be generated by the system, but for evaluation purposes,
        we use a placeholder that will match any retrieved document containing the answer.
        
        Args:
            output_path: Path to save the sample dataset
            
        Returns:
            EmbeddingQAFinetuneDataset object
        """
        # Load and split the corpus into chunks for better evaluation
        documents = self._load_documents()
        
        # Sample queries based on astronomy corpus
        queries = [
            "What is the largest galaxy in our local cluster?",
            "What is the expected timeline for the collision between Andromeda and the Milky Way?",
            "What is the distance to the Andromeda galaxy in light-years?",
            "How many galaxies are in the Local Group?",
            "What is the name of the black hole at the center of the Milky Way?",
            "What percentage of the universe is dark matter?",
            "What is the temperature of the cosmic microwave background?",
            "When was the first exoplanet discovered?",
            "What year was the Hubble Space Telescope launched?",
            "When were gravitational waves first detected?"
        ]
        
        # Use actual node IDs from loaded documents
        node_ids = [doc.node_id for doc in documents]
        
        corpus_dict = {}
        for doc in documents:
            corpus_dict[doc.node_id] = doc.get_content()
        
        # All queries point to the first document (which contains all the text)
        relevant_doc_ids = [[node_ids[0]] for _ in queries]
        
        return self.generate_from_custom_data(
            queries=queries,
            relevant_doc_ids=relevant_doc_ids,
            corpus_dict=corpus_dict,
            output_path=output_path
        )

