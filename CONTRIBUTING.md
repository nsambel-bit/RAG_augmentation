# Contributing to RAG Augmentation

First off, thank you for considering contributing to RAG Augmentation! It's people like you that make this project better.

## Code of Conduct

This project and everyone participating in it is governed by respect and professionalism. By participating, you are expected to uphold this standard.

## How Can I Contribute?

### Reporting Bugs

Before creating bug reports, please check existing issues to avoid duplicates. When creating a bug report, include:

- **Clear title and description**
- **Steps to reproduce** the issue
- **Expected behavior** vs actual behavior
- **System information**: OS, Python version, relevant package versions
- **Code samples** or error messages
- **Screenshots** if applicable

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion, include:

- **Clear title and description**
- **Use case**: Why would this enhancement be useful?
- **Proposed solution** or implementation approach
- **Alternatives considered**

### Pull Requests

1. **Fork the repository** and create your branch from `main`
2. **Install dependencies**: `pip install -r requirements.txt`
3. **Make your changes**
4. **Add tests** for any new functionality
5. **Ensure all tests pass**: `pytest tests/ -v`
6. **Update documentation** if needed
7. **Commit with clear messages**
8. **Push to your fork** and submit a pull request

## Development Setup

### 1. Clone and Setup

```bash
git clone https://github.com/yourusername/RAG_augmentation.git
cd RAG_augmentation

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install pytest pytest-cov mypy black flake8 isort
```

### 2. Run Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_evaluator.py -v
```

### 3. Code Style

We follow Python best practices:

```bash
# Format code with black
black src/ tests/

# Sort imports with isort
isort src/ tests/

# Lint with flake8
flake8 src/ tests/ --max-line-length=100

# Type check with mypy
mypy src/
```

## Coding Guidelines

### Python Style

- Follow [PEP 8](https://pep8.org/)
- Use type hints for function signatures
- Write docstrings for all public functions/classes
- Keep functions focused and under 50 lines when possible
- Use meaningful variable names

### Example Function

```python
def calculate_metrics(
    retrieved_ids: List[str],
    expected_ids: List[str]
) -> Dict[str, float]:
    """
    Calculate retrieval metrics from IDs.
    
    Args:
        retrieved_ids: List of retrieved document IDs
        expected_ids: List of expected relevant document IDs
        
    Returns:
        Dictionary with 'hit_rate' and 'mrr' keys
        
    Raises:
        ValueError: If lists are empty
    """
    if not retrieved_ids or not expected_ids:
        raise ValueError("Lists cannot be empty")
    
    # Implementation here
    return {"hit_rate": 0.0, "mrr": 0.0}
```

### Testing Guidelines

- Write tests for all new features
- Aim for >80% code coverage
- Use descriptive test names: `test_<function>_<scenario>_<expected>`
- Use fixtures for common setup
- Mock external dependencies (API calls, file I/O)

### Example Test

```python
def test_evaluate_model_with_perfect_retrieval():
    """Test that perfect retrieval yields 1.0 metrics."""
    evaluator = RAGEvaluator(corpus_path="data/test.txt")
    metrics = evaluator.evaluate_model(
        embed_model=mock_model,
        qa_dataset=perfect_dataset
    )
    assert metrics['hit_rate'] == 1.0
    assert metrics['mrr'] == 1.0
```

## Documentation

### Docstrings

Use Google-style docstrings:

```python
def process_corpus(corpus_path: str, chunk_size: int = 512) -> List[str]:
    """
    Process corpus into chunks.
    
    Args:
        corpus_path: Path to the corpus file
        chunk_size: Maximum size of each chunk in characters
        
    Returns:
        List of text chunks
        
    Raises:
        FileNotFoundError: If corpus file doesn't exist
        ValueError: If chunk_size is less than 1
        
    Example:
        >>> chunks = process_corpus("data/corpus.txt", chunk_size=256)
        >>> len(chunks)
        42
    """
```

### README Updates

When adding features, update:
- Feature list
- Usage examples
- Configuration options
- Troubleshooting section (if applicable)

## Commit Messages

Use clear, descriptive commit messages:

```
Add text-based evaluation for robust metrics

- Implement text overlap checking instead of ID matching
- Fix issues with UUID mismatches across sessions
- Update tests to verify text-based matching
- Add progress bars to evaluation loop

Fixes #123
```

### Commit Message Format

```
<type>: <subject>

<body>

<footer>
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, no logic change)
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

## Project Structure

```
RAG_augmentation/
├── src/                  # Source code
│   ├── dataset_generator.py
│   ├── fine_tuner.py
│   ├── evaluator.py
│   └── utils.py
├── tests/                # Test files
│   ├── test_dataset_generator.py
│   ├── test_fine_tuner.py
│   ├── test_evaluator.py
│   └── test_utils.py
├── data/                 # Sample data
├── main.py              # CLI entry point
├── config.py            # Configuration
└── requirements.txt     # Dependencies
```

## Questions?

- Open an issue with the `question` label
- Check existing issues and discussions
- Review documentation in `README.md` and `INSTALLATION.md`

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for contributing to RAG Augmentation! 🚀

