# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2024-11-07

### Added
- **Core Modules**
  - `dataset_generator.py`: Synthetic QA dataset generation from corpus
  - `fine_tuner.py`: Embedding model fine-tuning using Sentence Transformers
  - `evaluator.py`: RAG evaluation framework with Hit Rate and MRR metrics
  - `utils.py`: Helper functions for file I/O and data processing

- **Features**
  - Text-based evaluation for robust metric calculation
  - Support for custom corpora in plain text format
  - Configurable training parameters (epochs, batch size, learning rate)
  - CLI interface with multiple options
  - Progress bars for long-running operations
  - Automatic dataset generation with sample queries

- **Testing**
  - Comprehensive unit tests for all modules (50+ tests)
  - Integration tests for end-to-end workflows
  - Pytest configuration with coverage support
  - Mock tests for external dependencies

- **Documentation**
  - README.md with complete usage guide
  - QUICKSTART.md for 5-minute setup
  - INSTALLATION.md with detailed troubleshooting
  - PROJECT_SUMMARY.md with technical overview
  - Example custom corpus for testing
  - Inline code documentation with docstrings

- **Configuration**
  - Environment-based configuration with .env support
  - Command-line argument parsing
  - Multiple fine-tuning presets (quick, standard, thorough)

- **Infrastructure**
  - requirements.txt with all dependencies
  - setup.py for package installation
  - pytest.ini for test configuration
  - .gitignore for clean repository
  - Setup scripts for Unix/Windows

### Fixed
- Unicode encoding issues on Windows consoles
- Metric calculation for newer llama-index API versions
- Node ID mismatch in evaluation by implementing text-based matching
- Import compatibility across different llama-index versions

### Technical Details
- **Supported Models**: BAAI/bge-small-en-v1.5 and other Sentence Transformer models
- **Python Version**: 3.8+
- **Key Dependencies**: llama-index 0.14.7+, sentence-transformers 5.1.2+
- **Evaluation Metrics**: Hit Rate (Recall@K), Mean Reciprocal Rank (MRR)

### Known Limitations
- Evaluation uses text-based matching instead of strict ID matching
- Single corpus per evaluation (multi-corpus support planned)
- Requires significant RAM for large corpora (4GB+ recommended)

## [Unreleased]

### Planned Features
- Multi-corpus support
- Distributed training capabilities
- Additional evaluation metrics (NDCG, MAP)
- Web UI for easier usage
- Model versioning and tracking
- Integration with MLflow/Weights & Biases
- Multimodal support (text + images)
- Automated hyperparameter tuning

---

For more details, see the [README](README.md) and [documentation](INSTALLATION.md).

