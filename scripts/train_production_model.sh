#!/bin/bash
# Production Model Training Script for Tamandua ML
#
# This script orchestrates the complete workflow for training a production-ready
# Malware-SMELL model from scratch.
#
# Usage:
#   # Full pipeline (recommended)
#   ./train_production_model.sh --full
#
#   # Quick test with synthetic data
#   ./train_production_model.sh --quick
#
#   # Skip dataset acquisition (use existing)
#   ./train_production_model.sh --skip-dataset
#
# Prerequisites:
#   - Python 3.10+
#   - pip install -r requirements.txt
#   - Kaggle API credentials (~/.kaggle/kaggle.json) [optional]
#   - 100GB+ free disk space
#   - GPU recommended (NVIDIA with CUDA)

set -e  # Exit on error
set -u  # Exit on undefined variable

# =============================================================================
# Configuration
# =============================================================================

# Directories
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${BASE_DIR}/data"
MODELS_DIR="${BASE_DIR}/models"
SCRIPTS_DIR="${BASE_DIR}/scripts"
REPORTS_DIR="${BASE_DIR}/evaluation_reports"

# Model version
MODEL_VERSION="${MODEL_VERSION:-1.0.0}"
MODEL_OUTPUT="${MODELS_DIR}/v${MODEL_VERSION}"

# Dataset configuration
MALIMG_DIR="${DATA_DIR}/malimg"
MALEVIS_DIR="${DATA_DIR}/malevis"
MALWARE_BAZAAR_DIR="${DATA_DIR}/malware_bazaar"
GOODWARE_DIR="${DATA_DIR}/goodware"
PRODUCTION_DIR="${DATA_DIR}/production"

# Training configuration
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LEARNING_RATE="${LEARNING_RATE:-0.0001}"

# Flags
SKIP_DATASET=false
QUICK_MODE=false
SYNTHETIC_MODE=false
SKIP_EVALUATION=false

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# =============================================================================
# Helper Functions
# =============================================================================

log() {
    echo -e "${BLUE}[$(date +'%Y-%m-%d %H:%M:%S')]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[$(date +'%Y-%m-%d %H:%M:%S')] ✓${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[$(date +'%Y-%m-%d %H:%M:%S')] ⚠${NC} $1"
}

log_error() {
    echo -e "${RED}[$(date +'%Y-%m-%d %H:%M:%S')] ✗${NC} $1"
}

check_dependencies() {
    log "Checking dependencies..."

    # Check Python
    if ! command -v python3 &> /dev/null; then
        log_error "Python 3 not found. Install Python 3.10+ first."
        exit 1
    fi

    # Check Python version
    PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
    PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d'.' -f1)
    PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d'.' -f2)

    if [ "$PYTHON_MAJOR" -lt 3 ] || { [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 10 ]; }; then
        log_error "Python 3.10+ required (found $PYTHON_VERSION)"
        exit 1
    fi

    log_success "Python $PYTHON_VERSION found"

    # Check required packages
    python3 -c "import torch; import numpy; import PIL; import sklearn" 2>/dev/null || {
        log_error "Required Python packages missing. Run: pip install -r requirements.txt"
        exit 1
    }

    log_success "Required packages installed"

    # Check disk space
    AVAILABLE_SPACE=$(df -BG "$BASE_DIR" | awk 'NR==2 {print $4}' | sed 's/G//')
    if [ "$AVAILABLE_SPACE" -lt 50 ]; then
        log_warning "Low disk space: ${AVAILABLE_SPACE}GB (recommend 100GB+)"
    else
        log_success "Disk space: ${AVAILABLE_SPACE}GB available"
    fi

    # Check GPU
    if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        GPU_NAME=$(python3 -c "import torch; print(torch.cuda.get_device_name(0))")
        log_success "GPU detected: $GPU_NAME"
    else
        log_warning "No GPU detected. Training will use CPU (slower)"
    fi
}

create_directories() {
    log "Creating directory structure..."

    mkdir -p "$DATA_DIR"
    mkdir -p "$MODELS_DIR"
    mkdir -p "$REPORTS_DIR"

    log_success "Directories created"
}

# =============================================================================
# Dataset Acquisition
# =============================================================================

download_malimg() {
    log "Downloading Malimg dataset (9,339 samples, 25 families)..."

    if [ -d "$MALIMG_DIR/processed" ]; then
        log_success "Malimg already downloaded"
        return 0
    fi

    # Check for Kaggle credentials
    if [ -f "$HOME/.kaggle/kaggle.json" ]; then
        log "Using Kaggle API..."
        python3 "$SCRIPTS_DIR/download_malimg.py" \
            --output "$MALIMG_DIR" \
            --kaggle \
            --prepare-for-training \
            --create-splits
    else
        log_warning "Kaggle credentials not found at ~/.kaggle/kaggle.json"
        log_warning "Please download manually from: https://www.kaggle.com/datasets/keerthicheepurupalli/malimg-dataset"
        log_warning "Then run: python3 scripts/download_malimg.py --input /path/to/malimg.zip --output $MALIMG_DIR --extract-only --prepare-for-training"
        exit 1
    fi

    log_success "Malimg downloaded"
}

download_malevis() {
    log "Generating synthetic MaleVis dataset (5,000 samples)..."
    log_warning "NOTE: Synthetic data for development only. Production models need real malware."

    if [ -d "$MALEVIS_DIR/processed" ]; then
        log_success "MaleVis already generated"
        return 0
    fi

    python3 "$SCRIPTS_DIR/download_malevis.py" \
        --output "$MALEVIS_DIR" \
        --synthetic \
        --count 5000 \
        --prepare-for-training \
        --create-splits

    log_success "Synthetic MaleVis generated"
}

acquire_goodware() {
    log "Collecting goodware samples from system (10,000 target)..."

    if [ -d "$GOODWARE_DIR" ] && [ "$(find "$GOODWARE_DIR" -type f | wc -l)" -gt 5000 ]; then
        log_success "Goodware already collected ($(find "$GOODWARE_DIR" -type f | wc -l) files)"
        return 0
    fi

    python3 "$SCRIPTS_DIR/acquire_goodware.py" \
        --output "$GOODWARE_DIR" \
        --source system \
        --count 10000 \
        --verify-signatures

    COLLECTED=$(find "$GOODWARE_DIR" -type f | wc -l)
    log_success "Collected $COLLECTED goodware samples"
}

prepare_production_dataset() {
    log "Merging datasets and creating train/val/test splits..."

    if [ -d "$PRODUCTION_DIR/train" ]; then
        log_success "Production dataset already prepared"
        return 0
    fi

    # Build command with available datasets
    CMD="python3 $SCRIPTS_DIR/prepare_datasets.py --output $PRODUCTION_DIR"

    if [ -d "$MALIMG_DIR/processed" ]; then
        CMD="$CMD --malimg $MALIMG_DIR/processed"
    fi

    if [ "$SYNTHETIC_MODE" = true ] && [ -d "$MALEVIS_DIR/processed" ]; then
        CMD="$CMD --malevis $MALEVIS_DIR/processed"
    fi

    if [ -d "$MALWARE_BAZAAR_DIR" ]; then
        CMD="$CMD --malware-bazaar $MALWARE_BAZAAR_DIR"
    fi

    if [ -d "$GOODWARE_DIR" ]; then
        CMD="$CMD --goodware $GOODWARE_DIR"
    fi

    # Add split ratios
    CMD="$CMD --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15 --seed 42"

    eval "$CMD"

    log_success "Production dataset prepared"
}

validate_dataset() {
    log "Validating dataset integrity..."

    python3 "$SCRIPTS_DIR/prepare_datasets.py" --validate "$PRODUCTION_DIR"

    if [ $? -eq 0 ]; then
        log_success "Dataset validation passed"
    else
        log_error "Dataset validation failed"
        exit 1
    fi
}

# =============================================================================
# Model Training
# =============================================================================

train_model() {
    log "Starting model training..."
    log "Configuration:"
    log "  - Output: $MODEL_OUTPUT"
    log "  - Epochs: $EPOCHS"
    log "  - Batch size: $BATCH_SIZE"
    log "  - Learning rate: $LEARNING_RATE"

    if [ "$QUICK_MODE" = true ]; then
        log_warning "Quick mode: Using synthetic data and 10 epochs"

        python3 "$SCRIPTS_DIR/training_pipeline.py" \
            --mode quick \
            --output_dir "$MODEL_OUTPUT" \
            --epochs 10
    else
        python3 "$SCRIPTS_DIR/training_pipeline.py" \
            --mode full \
            --data_dir "$PRODUCTION_DIR" \
            --output_dir "$MODEL_OUTPUT" \
            --epochs "$EPOCHS" \
            --batch_size "$BATCH_SIZE"
    fi

    if [ $? -eq 0 ]; then
        log_success "Training complete"
    else
        log_error "Training failed"
        exit 1
    fi
}

# =============================================================================
# Model Evaluation
# =============================================================================

evaluate_model() {
    log "Evaluating model on test set..."

    EVAL_OUTPUT="${REPORTS_DIR}/v${MODEL_VERSION}"

    python3 "$SCRIPTS_DIR/evaluate_model.py" \
        --model "$MODEL_OUTPUT" \
        --test-data "$PRODUCTION_DIR/test" \
        --full-report \
        --output-dir "$EVAL_OUTPUT"

    if [ $? -eq 0 ]; then
        log_success "Evaluation complete"
        log "Reports saved to: $EVAL_OUTPUT"

        # Print summary
        if [ -f "$EVAL_OUTPUT/evaluation_summary.txt" ]; then
            echo ""
            cat "$EVAL_OUTPUT/evaluation_summary.txt"
            echo ""
        fi
    else
        log_error "Evaluation failed"
        exit 1
    fi
}

# =============================================================================
# Deployment Preparation
# =============================================================================

prepare_deployment() {
    log "Preparing model for deployment..."

    # Create model card
    cat > "$MODEL_OUTPUT/MODEL_CARD.md" << EOF
# Malware-SMELL Production Model v${MODEL_VERSION}

## Training Information
- **Date**: $(date +'%Y-%m-%d')
- **Dataset**: Production (Malimg + Goodware)
- **Epochs**: $EPOCHS
- **Batch Size**: $BATCH_SIZE
- **Learning Rate**: $LEARNING_RATE

## Files
- \`encoder.pt\`: Model weights
- \`markers.pkl\`: Similarity/dissimilarity markers
- \`reference_embeddings.npz\`: Reference database
- \`metadata.json\`: Model metadata
- \`training_config.json\`: Training configuration

## Deployment
\`\`\`bash
# Copy to ML service
cp -r models/v${MODEL_VERSION}/* /path/to/tamandua_ml/models/

# Update config
echo '{"model_path": "models/v${MODEL_VERSION}"}' > config/model_config.json

# Restart service
systemctl restart tamandua-ml
\`\`\`

## Performance
See \`evaluation_reports/v${MODEL_VERSION}/evaluation_summary.txt\`

EOF

    # Calculate checksums
    log "Calculating file checksums..."
    (
        cd "$MODEL_OUTPUT"
        sha256sum encoder.pt markers.pkl reference_embeddings.npz metadata.json > SHA256SUMS
    )

    log_success "Deployment files prepared"
    log "Model card: $MODEL_OUTPUT/MODEL_CARD.md"
    log "Checksums: $MODEL_OUTPUT/SHA256SUMS"
}

# =============================================================================
# Main Pipeline
# =============================================================================

run_full_pipeline() {
    log "=========================================="
    log "Tamandua ML Production Training Pipeline"
    log "=========================================="
    log "Model Version: v${MODEL_VERSION}"
    log "Mode: $([ "$QUICK_MODE" = true ] && echo "QUICK (testing)" || echo "FULL (production)")"
    log ""

    # Phase 1: Setup
    check_dependencies
    create_directories

    # Phase 2: Dataset Acquisition
    if [ "$SKIP_DATASET" = false ]; then
        log ""
        log "Phase 2: Dataset Acquisition"
        log "=========================================="

        download_malimg

        if [ "$SYNTHETIC_MODE" = true ]; then
            download_malevis
        fi

        acquire_goodware
        prepare_production_dataset
        validate_dataset
    else
        log_warning "Skipping dataset acquisition (--skip-dataset)"
    fi

    # Phase 3: Training
    log ""
    log "Phase 3: Model Training"
    log "=========================================="
    train_model

    # Phase 4: Evaluation
    if [ "$SKIP_EVALUATION" = false ]; then
        log ""
        log "Phase 4: Model Evaluation"
        log "=========================================="
        evaluate_model
    else
        log_warning "Skipping evaluation (--skip-evaluation)"
    fi

    # Phase 5: Deployment Preparation
    log ""
    log "Phase 5: Deployment Preparation"
    log "=========================================="
    prepare_deployment

    # Summary
    log ""
    log "=========================================="
    log_success "Pipeline Complete!"
    log "=========================================="
    log "Model: $MODEL_OUTPUT"
    log "Reports: ${REPORTS_DIR}/v${MODEL_VERSION}"
    log ""
    log "Next steps:"
    log "  1. Review evaluation report: ${REPORTS_DIR}/v${MODEL_VERSION}/evaluation_summary.txt"
    log "  2. Check model card: $MODEL_OUTPUT/MODEL_CARD.md"
    log "  3. Deploy to production (see MODEL_CARD.md)"
    log ""
}

# =============================================================================
# Argument Parsing
# =============================================================================

print_usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Options:
    --full              Run full pipeline with real data (default)
    --quick             Quick test with synthetic data (10 epochs)
    --synthetic         Include synthetic MaleVis data
    --skip-dataset      Skip dataset acquisition (use existing)
    --skip-evaluation   Skip model evaluation
    --version VERSION   Set model version (default: 1.0.0)
    --epochs N          Training epochs (default: 50)
    --batch-size N      Batch size (default: 32)
    --lr RATE           Learning rate (default: 0.0001)
    -h, --help          Show this help message

Examples:
    # Full production training
    $0 --full

    # Quick test
    $0 --quick

    # Resume training with existing dataset
    $0 --skip-dataset --epochs 100

    # Custom configuration
    $0 --version 1.1.0 --epochs 75 --batch-size 64

EOF
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --full)
            QUICK_MODE=false
            shift
            ;;
        --quick)
            QUICK_MODE=true
            shift
            ;;
        --synthetic)
            SYNTHETIC_MODE=true
            shift
            ;;
        --skip-dataset)
            SKIP_DATASET=true
            shift
            ;;
        --skip-evaluation)
            SKIP_EVALUATION=true
            shift
            ;;
        --version)
            MODEL_VERSION="$2"
            MODEL_OUTPUT="${MODELS_DIR}/v${MODEL_VERSION}"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --lr)
            LEARNING_RATE="$2"
            shift 2
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            log_error "Unknown option: $1"
            print_usage
            exit 1
            ;;
    esac
done

# =============================================================================
# Execute Pipeline
# =============================================================================

run_full_pipeline
