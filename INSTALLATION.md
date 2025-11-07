# Installation Guide

Complete guide for installing and setting up the RAG Embedding Fine-Tuning System.

## Prerequisites

- **Python**: 3.8 or higher
- **pip**: Latest version recommended
- **RAM**: 4GB minimum, 8GB+ recommended
- **Disk Space**: ~2GB for models and dependencies
- **GPU**: Optional but recommended for faster fine-tuning

## Installation Methods

### Method 1: Standard Installation (Recommended)

#### Step 1: Clone or Download

```bash
# If using git
git clone <repository-url>
cd RAG_augmentation

# Or download and extract the ZIP file
cd RAG_augmentation
```

#### Step 2: Create Virtual Environment

**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

Verify activation:
```bash
# You should see (venv) in your prompt
which python  # Should point to venv/bin/python
```

#### Step 3: Upgrade pip

```bash
python -m pip install --upgrade pip
```

#### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `llama-index` - RAG framework
- `sentence-transformers` - Embedding fine-tuning
- `pandas` - Data processing
- `pytest` - Testing framework
- And other dependencies

Installation may take 5-10 minutes depending on your internet speed.

#### Step 5: Verify Installation

```bash
python -c "import llama_index; import sentence_transformers; print('✓ Installation successful!')"
```

### Method 2: Development Installation

For contributors who want to run tests and make code changes:

```bash
# Install in editable mode with dev dependencies
pip install -e ".[dev]"
```

This installs additional tools:
- `pytest` and `pytest-cov` for testing
- `mypy` for type checking
- `black` for code formatting
- `flake8` for linting

## Troubleshooting Installation

### Issue: pip install fails with permission error

**Solution**: Use `--user` flag or virtual environment
```bash
pip install --user -r requirements.txt
```

### Issue: Cannot create virtual environment

**Solution**: Install venv package
```bash
# Ubuntu/Debian
sudo apt-get install python3-venv

# Windows - should be included with Python
python -m pip install virtualenv
python -m virtualenv venv
```

### Issue: llama-index version conflicts

**Solution**: Install specific versions
```bash
pip install llama-index==0.9.48 --force-reinstall
```

### Issue: Slow installation

**Solution**: Use pip cache or a faster mirror
```bash
pip install -r requirements.txt --cache-dir ~/.cache/pip
```

### Issue: CUDA/GPU related errors

**Solution**: Install CPU-only version (will work but slower)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Verification

### Test 1: Check Imports

```bash
python -c "
from src.dataset_generator import SyntheticDatasetGenerator
from src.fine_tuner import EmbeddingFineTuner
from src.evaluator import RAGEvaluator
print('✓ All modules imported successfully')
"
```

### Test 2: Run Unit Tests

```bash
pytest tests/ -v
```

Expected output:
```
tests/test_utils.py::TestLoadCorpus::test_load_corpus_success PASSED
tests/test_utils.py::TestLoadCorpus::test_load_corpus_file_not_found PASSED
...
======================== X passed in Y.YYs ========================
```

### Test 3: Run Quick Example

```bash
python main.py --baseline-only
```

This should:
1. Load the sample corpus
2. Generate a sample dataset
3. Evaluate the baseline model
4. Display results

## Post-Installation Setup

### Optional: Environment Variables

Copy the example environment file:
```bash
cp .env.example .env
```

Edit `.env` to configure:
```bash
# If using OpenAI for QA generation
OPENAI_API_KEY=sk-...

# If using gated Hugging Face models
HUGGINGFACE_TOKEN=hf_...

# Custom configurations
EPOCHS=5
BATCH_SIZE=16
```

### Optional: Download Models in Advance

Pre-download the base embedding model:
```bash
python -c "
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
model = HuggingFaceEmbedding(model_name='BAAI/bge-small-en-v1.5')
print('✓ Model downloaded')
"
```

This downloads ~130MB and caches it locally.

## Next Steps

1. **Quick Start**: Follow [QUICKSTART.md](QUICKSTART.md) for basic usage
2. **Run Tests**: `pytest tests/ -v` to ensure everything works
3. **Try Examples**: Run `python main.py` to see the full pipeline
4. **Read Docs**: Check [README.md](README.md) for detailed documentation

## Updating

To update dependencies:

```bash
# Activate virtual environment
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Update packages
pip install --upgrade -r requirements.txt
```

## Uninstallation

To completely remove the installation:

```bash
# Deactivate virtual environment
deactivate

# Remove virtual environment
rm -rf venv  # Linux/Mac
# or
rmdir /s venv  # Windows

# Optionally remove generated files
rm -rf outputs/ finetuned_bge/ __pycache__/
```

## System Requirements

### Minimum
- CPU: 2 cores
- RAM: 4GB
- Storage: 2GB
- Python: 3.8+

### Recommended
- CPU: 4+ cores
- RAM: 8GB+
- Storage: 5GB
- GPU: NVIDIA with 4GB+ VRAM
- Python: 3.9+

### For Large-Scale Fine-Tuning
- CPU: 8+ cores
- RAM: 16GB+
- Storage: 10GB+
- GPU: NVIDIA with 8GB+ VRAM (e.g., RTX 3070 or better)

## Platform-Specific Notes

### Windows
- Use PowerShell or Command Prompt
- Some packages may require Visual C++ Build Tools
- Path separators: use `\` or `\\` in paths

### Linux
- Most straightforward installation
- May need `python3-dev` package
- Use `python3` and `pip3` commands

### macOS
- Use `python3` command
- May need Xcode Command Line Tools: `xcode-select --install`
- Apple Silicon (M1/M2): Most packages now have ARM support

## Getting Help

If you encounter issues:

1. **Check error messages**: Often contain solution hints
2. **Update pip**: `pip install --upgrade pip`
3. **Clear cache**: `pip cache purge`
4. **Fresh install**: Delete venv and recreate
5. **Check versions**: Ensure Python 3.8+
6. **Search errors**: Copy error to search engine
7. **Create issue**: Report on GitHub with error details

## FAQ

**Q: Do I need a GPU?**
A: No, but it speeds up fine-tuning significantly (10x+).

**Q: How much disk space do I need?**
A: Minimum 2GB, but 5GB+ recommended for models and outputs.

**Q: Can I use a different embedding model?**
A: Yes! Modify `BASE_EMBED_MODEL` in config.py or use `--base-model` flag.

**Q: Installation is stuck. What do I do?**
A: Try with `pip install -r requirements.txt -v` to see progress.

**Q: Do I need OpenAI API for this?**
A: No, it's optional and only used for advanced QA generation.

---

**Ready to use the system?** Continue to [QUICKSTART.md](QUICKSTART.md)!

