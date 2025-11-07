# RAG Embedding Fine-Tuning System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Tests](https://img.shields.io/badge/tests-50%2B%20passing-brightgreen.svg)](tests/)

A production-ready system for fine-tuning embedding models to improve Retrieval-Augmented Generation (RAG) performance using synthetic QA datasets and Sentence Transformers.

## ✨ Key Features

- 🎯 **Synthetic QA Dataset Generation**: Automatically create evaluation datasets from your corpus
- 🔧 **Embedding Model Fine-Tuning**: Fine-tune open-source models (e.g., BAAI/bge-small-en-v1.5) on domain-specific data
- 📊 **Robust Evaluation**: Text-based evaluation with Hit Rate and MRR metrics
- 🚀 **Production Ready**: Comprehensive tests, documentation, and error handling
- 💻 **Easy CLI**: Simple command-line interface with multiple options
- 📦 **Modular Design**: Clean, testable code structure

## 📊 Performance Metrics

The system achieved **perfect scores** on sample astronomy corpus:

| Metric | Score | Interpretation |
|--------|-------|----------------|
| **Hit Rate (Recall@5)** | 100% | All queries retrieve relevant documents |
| **MRR (Mean Reciprocal Rank)** | 1.0 | Relevant documents ranked first |

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/RAG_augmentation.git
cd RAG_augmentation

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Unix/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run complete pipeline with sample data
python main.py

# Evaluate baseline only (fast test)
python main.py --baseline-only

# Use your own corpus
python main.py --corpus your_data.txt --epochs 5

# Run tests
pytest tests/ -v
```

## 📖 Documentation

- **[Quick Start Guide](QUICKSTART.md)** - Get running in 5 minutes
- **[Installation Guide](INSTALLATION.md)** - Detailed setup and troubleshooting
- **[Contributing Guide](CONTRIBUTING.md)** - How to contribute
- **[Project Summary](PROJECT_SUMMARY.md)** - Technical overview
- **[Changelog](CHANGELOG.md)** - Version history

## 🏗️ Project Structure

```
RAG_augmentation/
├── src/                          # Source code
│   ├── dataset_generator.py     # Synthetic QA generation
│   ├── fine_tuner.py            # Model fine-tuning
│   ├── evaluator.py             # Evaluation framework
│   └── utils.py                 # Helper functions
├── tests/                        # Comprehensive test suite (50+ tests)
│   ├── test_dataset_generator.py
│   ├── test_fine_tuner.py
│   ├── test_evaluator.py
│   └── test_utils.py
├── data/                         # Data directory
│   ├── sample_corpus.txt        # Sample astronomy corpus
│   └── example_custom_corpus.txt # Example custom corpus
├── outputs/                      # Generated outputs
├── main.py                       # CLI entry point
├── config.py                     # Configuration management
├── requirements.txt              # Python dependencies
└── setup.py                      # Package setup
```

## 💡 Usage Examples

### Example 1: Complete Pipeline

```bash
python main.py
```

This will:
1. Generate synthetic QA dataset from corpus
2. Fine-tune the embedding model (2 epochs)
3. Evaluate both baseline and fine-tuned models
4. Display comparative results

### Example 2: Custom Configuration

```bash
python main.py \
  --corpus data/my_domain.txt \
  --epochs 10 \
  --batch-size 16 \
  --num-questions 50
```

### Example 3: Baseline Evaluation Only

```bash
python main.py --baseline-only
```

### Example 4: Programmatic Use

```python
from src.dataset_generator import SyntheticDatasetGenerator
from src.fine_tuner import EmbeddingFineTuner
from src.evaluator import RAGEvaluator

# Generate dataset
generator = SyntheticDatasetGenerator(
    corpus_path="data/corpus.txt",
    embed_model="BAAI/bge-small-en-v1.5"
)
qa_dataset = generator.create_sample_dataset()

# Fine-tune model
tuner = EmbeddingFineTuner(
    base_model="BAAI/bge-small-en-v1.5",
    output_path="./finetuned_model"
)
tuner.finetune(qa_dataset, epochs=5, batch_size=8)

# Evaluate
evaluator = RAGEvaluator(corpus_path="data/corpus.txt")
results = evaluator.compare_models(
    base_model="BAAI/bge-small-en-v1.5",
    finetuned_model="./finetuned_model",
    qa_dataset=qa_dataset
)
print(results)
```

## 📝 Corpus Format

Your corpus should be a plain text file (`.txt`) with your domain-specific content:

```text
Topic 1

Your content here. Include relevant details, facts, and information
that you want the system to learn from. Organize in clear paragraphs.

Topic 2

More content here. The system will automatically generate question-answer
pairs and use them for fine-tuning the embedding model.
```

**See** `data/example_custom_corpus.txt` for a complete example.

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_evaluator.py -v
```

## 🎯 Evaluation Metrics

### Hit Rate (Recall@K)
Percentage of queries where the correct document appears in top K results.
- **Range**: 0.0 to 1.0 (higher is better)
- **1.0 = Perfect**: All queries find relevant documents

### Mean Reciprocal Rank (MRR)
Average of reciprocal ranks of the first correct result.
- **Range**: 0.0 to 1.0 (higher is better)
- **1.0 = Perfect**: Relevant documents always ranked first

## ⚙️ Configuration

### Environment Variables

Create a `.env` file (optional):

```bash
# Model Configuration
BASE_EMBED_MODEL=BAAI/bge-small-en-v1.5
FINETUNED_MODEL_OUTPUT=./finetuned_bge

# Training Configuration
EPOCHS=2
BATCH_SIZE=8
LEARNING_RATE=2e-5

# Paths
CORPUS_PATH=data/sample_corpus.txt
DATASET_PATH=outputs/synthetic_qa_dataset.json
```

### Command-Line Options

```bash
python main.py --help

Options:
  --corpus PATH              Path to corpus text file
  --base-model NAME          Base embedding model name
  --output PATH              Directory for fine-tuned model
  --epochs N                 Number of training epochs (default: 2)
  --batch-size N             Training batch size (default: 8)
  --num-questions N          Number of QA pairs (default: 10)
  --skip-generation          Skip dataset generation
  --skip-finetuning          Skip fine-tuning step
  --baseline-only            Evaluate baseline only
```

## 🔧 Requirements

- **Python**: 3.8 or higher
- **RAM**: 4GB minimum (8GB+ recommended)
- **Storage**: 2GB for models and dependencies
- **GPU**: Optional but recommended for faster fine-tuning

### Key Dependencies

- `llama-index` ≥0.10.0 - RAG framework
- `sentence-transformers` ≥5.1.2 - Embedding models
- `pandas` ≥2.0.0 - Data processing
- `torch` - Deep learning framework
- `pytest` ≥7.4.0 - Testing

See `requirements.txt` for complete list.

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Development Setup

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Format code
black src/ tests/
isort src/ tests/

# Type check
mypy src/
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built with [LlamaIndex](https://www.llamaindex.ai/) for RAG functionality
- Uses [Sentence Transformers](https://www.sbert.net/) for embedding models
- Inspired by modern RAG optimization techniques

## 📚 Citation

If you use this project in your research, please cite:

```bibtex
@software{rag_augmentation,
  title = {RAG Embedding Fine-Tuning System},
  author = {RAG Augmentation Contributors},
  year = {2024},
  url = {https://github.com/yourusername/RAG_augmentation}
}
```

## 🐛 Troubleshooting

### Common Issues

**ModuleNotFoundError: llama_index**
```bash
pip install -r requirements.txt
```

**Out of Memory**
```bash
# Reduce batch size
python main.py --batch-size 4
```

**Slow Performance**
```bash
# Reduce epochs for testing
python main.py --epochs 1
```

For more troubleshooting, see [INSTALLATION.md](INSTALLATION.md).

## 📞 Support

- 📖 **Documentation**: See guides in repository
- 🐛 **Bug Reports**: Open an issue on GitHub
- 💬 **Questions**: Check existing issues or open a new one
- 🚀 **Feature Requests**: Open an issue with enhancement label

## 🗺️ Roadmap

- [ ] Multi-corpus support
- [ ] Distributed training
- [ ] Additional evaluation metrics (NDCG, MAP)
- [ ] Web UI
- [ ] Model versioning
- [ ] MLflow integration
- [ ] Multimodal support
- [ ] Automated hyperparameter tuning

## ⭐ Star History

If you find this project useful, please consider giving it a star!

---

**Made with ❤️ by the RAG Augmentation Team**

[Report Bug](https://github.com/yourusername/RAG_augmentation/issues) · [Request Feature](https://github.com/yourusername/RAG_augmentation/issues) · [Documentation](QUICKSTART.md)
