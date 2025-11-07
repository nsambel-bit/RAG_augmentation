#!/bin/bash
# Setup script for RAG Embedding Fine-Tuning System (Unix/Mac)

echo "=========================================="
echo "RAG Fine-Tuning System Setup"
echo "=========================================="
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | grep -oE '[0-9]+\.[0-9]+' | head -1)
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" = "$required_version" ]; then 
    echo "✓ Python $python_version detected"
else
    echo "✗ Python 3.8+ required (found $python_version)"
    exit 1
fi

# Create virtual environment
echo ""
echo "Creating virtual environment..."
if [ -d "venv" ]; then
    echo "Virtual environment already exists. Skipping..."
else
    python3 -m venv venv
    echo "✓ Virtual environment created"
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate
echo "✓ Virtual environment activated"

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip -q
echo "✓ pip upgraded"

# Install dependencies
echo ""
echo "Installing dependencies..."
echo "(This may take 5-10 minutes)"
pip install -r requirements.txt
echo "✓ Dependencies installed"

# Verify installation
echo ""
echo "Verifying installation..."
python -c "import llama_index; import sentence_transformers; print('✓ Core libraries imported successfully')"

# Create .env from example
if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        cp .env.example .env
        echo "✓ Created .env file from template"
    fi
fi

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Activate environment: source venv/bin/activate"
echo "  2. Run quick start: python main.py --baseline-only"
echo "  3. Run full pipeline: python main.py"
echo "  4. Run tests: pytest tests/ -v"
echo ""
echo "For more information, see:"
echo "  - QUICKSTART.md for basic usage"
echo "  - README.md for full documentation"
echo "  - INSTALLATION.md for troubleshooting"
echo ""

