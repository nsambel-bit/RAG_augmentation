# Quick Start Guide

Get up and running with the RAG Embedding Fine-Tuning System in 5 minutes!

## Installation

### Step 1: Set Up Virtual Environment

```bash
# Navigate to the project directory
cd RAG_augmentation

# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# Unix/Mac:
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- LlamaIndex for RAG functionality
- Sentence Transformers for embedding fine-tuning
- pandas, numpy for data processing
- pytest for testing

## Basic Usage

### Option 1: Run the Complete Pipeline (Recommended)

```bash
python main.py
```

This will:
1. ✅ Generate a synthetic QA dataset from the sample corpus
2. ✅ Fine-tune the BAAI/bge-small-en-v1.5 embedding model
3. ✅ Evaluate both baseline and fine-tuned models
4. ✅ Display comparative results

Expected output:
```
============================================================
COMPARATIVE RESULTS
============================================================

| Metric                     | Baseline | Fine-Tuned | Improvement |
|---------------------------|----------|------------|-------------|
| Hit Rate (Recall@5)       | 0.8500   | 1.0000     | +17.6%      |
| MRR (Mean Reciprocal Rank)| 0.6250   | 0.9500     | +52.0%      |
```

### Option 2: Use Your Own Corpus

```bash
# Place your corpus in a text file
echo "Your domain-specific text here..." > my_corpus.txt

# Run with custom corpus
python main.py --corpus my_corpus.txt --num-questions 20 --epochs 5
```

### Option 3: Evaluate Baseline Only (Fast)

```bash
python main.py --baseline-only
```

This skips fine-tuning and only evaluates the baseline model.

## Understanding the Output

### Files Created

After running, you'll find:

```
RAG_augmentation/
├── outputs/
│   ├── synthetic_qa_dataset.json          # Generated QA pairs
│   └── retrieval_evaluation_comparison.csv # Results
└── finetuned_bge/                         # Fine-tuned model
    ├── config.json
    ├── pytorch_model.bin
    └── ...
```

### Metrics Explained

**Hit Rate (Recall@K)**: 
- Percentage of queries where the correct document appears in top K results
- Higher is better (1.0 = 100% perfect)
- Example: 0.85 means 85% of queries found the right document

**MRR (Mean Reciprocal Rank)**:
- Average position of the first correct result
- Higher is better (1.0 = always ranked first)
- Example: 0.63 means correct docs are typically ranked 2nd-3rd

### Interpretation Guide

| Hit Rate | Quality |
|----------|---------|
| ≥ 0.95   | 🟢 Excellent |
| 0.85-0.95| 🟡 Good |
| 0.70-0.85| 🟠 Fair |
| < 0.70   | 🔴 Poor |

## Advanced Usage

### Custom Configuration

```python
from src.dataset_generator import SyntheticDatasetGenerator
from src.fine_tuner import EmbeddingFineTuner
from src.evaluator import RAGEvaluator

# 1. Generate dataset
generator = SyntheticDatasetGenerator(
    corpus_path="data/sample_corpus.txt",
    embed_model="BAAI/bge-small-en-v1.5"
)
qa_dataset = generator.create_sample_dataset()

# 2. Fine-tune
tuner = EmbeddingFineTuner(
    base_model="BAAI/bge-small-en-v1.5",
    output_path="./my_model"
)
tuner.finetune(qa_dataset, epochs=5, batch_size=16)

# 3. Evaluate
evaluator = RAGEvaluator(corpus_path="data/sample_corpus.txt")
results = evaluator.compare_models(
    base_model="BAAI/bge-small-en-v1.5",
    finetuned_model="./my_model",
    qa_dataset=qa_dataset
)
```

### Command Line Options

```bash
# Skip dataset generation (use existing)
python main.py --skip-generation

# Skip fine-tuning (use existing model)
python main.py --skip-finetuning

# Custom epochs and batch size
python main.py --epochs 10 --batch-size 16

# Save results to specific location
python main.py --results my_results.csv
```

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_utils.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Troubleshooting

### Issue: ModuleNotFoundError for llama_index

**Solution**: Ensure you're in the virtual environment and have installed requirements:
```bash
pip install -r requirements.txt
```

### Issue: Out of Memory during fine-tuning

**Solution**: Reduce batch size:
```bash
python main.py --batch-size 4
```

### Issue: Fine-tuning takes too long

**Solution**: Use fewer epochs for testing:
```bash
python main.py --epochs 1
```

### Issue: Import errors with src modules

**Solution**: Run from project root directory:
```bash
cd RAG_augmentation
python main.py
```

## Next Steps

1. **Try with your data**: Replace the sample corpus with your domain-specific text
2. **Experiment with parameters**: Adjust epochs, batch size, and learning rate
3. **Integrate into your app**: Use the fine-tuned model in your RAG application
4. **Read the full docs**: Check README.md for detailed documentation

## Support

- 📖 Documentation: See README.md
- 🐛 Issues: Create an issue on GitHub
- 💬 Questions: Check the FAQ in README.md

---

**Need help?** Review the code examples in `main.py` or check the test files in `tests/` for more usage patterns.

