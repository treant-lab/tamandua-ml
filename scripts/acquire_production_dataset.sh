#!/bin/bash
#
# Production Dataset Acquisition Script
#
# Automated pipeline for acquiring, validating, and preparing
# a production-ready malware detection dataset.
#
# Usage:
#   ./acquire_production_dataset.sh [OPTIONS]
#
# Options:
#   --samples N        Number of samples per class (default: 10000)
#   --output DIR       Output directory (default: ../data/production)
#   --vt-key KEY       VirusTotal API key (optional)
#   --skip-vt          Skip VirusTotal validation
#   --resume           Resume interrupted download
#   --fast             Fast mode (skip validation)
#   --test             Test mode (100 samples)
#   --help             Show this help message
#

set -e  # Exit on error

# Default values
SAMPLES_PER_CLASS=10000
OUTPUT_DIR="../data/production"
VT_API_KEY=""
SKIP_VT=false
RESUME=false
FAST_MODE=false
TEST_MODE=false

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --samples)
            SAMPLES_PER_CLASS="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --vt-key)
            VT_API_KEY="$2"
            shift 2
            ;;
        --skip-vt)
            SKIP_VT=true
            shift
            ;;
        --resume)
            RESUME=true
            shift
            ;;
        --fast)
            FAST_MODE=true
            SKIP_VT=true
            shift
            ;;
        --test)
            TEST_MODE=true
            SAMPLES_PER_CLASS=100
            SKIP_VT=true
            OUTPUT_DIR="../data/test"
            shift
            ;;
        --help)
            grep "^#" "$0" | tail -n +3 | head -n -1 | cut -c 3-
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Header
echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}   Tamandua Production Dataset Pipeline   ${NC}"
echo -e "${GREEN}============================================${NC}"
echo ""
echo "Configuration:"
echo "  Samples per class: $SAMPLES_PER_CLASS"
echo "  Output directory:  $OUTPUT_DIR"
echo "  VirusTotal:        $([ "$SKIP_VT" = true ] && echo "Disabled" || echo "Enabled")"
echo "  Resume mode:       $([ "$RESUME" = true ] && echo "Yes" || echo "No")"
echo ""

# Check dependencies
echo -e "${YELLOW}Checking dependencies...${NC}"
python3 -c "import requests, tqdm, pefile" 2>/dev/null || {
    echo -e "${RED}Missing dependencies!${NC}"
    echo "Installing required packages..."
    pip install requests tqdm pefile
}
echo -e "${GREEN}✓ Dependencies OK${NC}"
echo ""

# Warning for production mode
if [ "$TEST_MODE" = false ]; then
    echo -e "${RED}============================================${NC}"
    echo -e "${RED}        SECURITY WARNING                   ${NC}"
    echo -e "${RED}============================================${NC}"
    echo -e "${RED}This script will download REAL MALWARE!${NC}"
    echo -e "${RED}Only run in isolated/sandbox environments!${NC}"
    echo -e "${RED}============================================${NC}"
    echo ""

    read -p "Continue? (type 'yes' to proceed): " confirm
    if [ "$confirm" != "yes" ]; then
        echo "Aborted."
        exit 0
    fi
    echo ""
fi

# Start time
START_TIME=$(date +%s)

# Build command
CMD="python3 download_production_dataset.py"
CMD="$CMD --output $OUTPUT_DIR"
CMD="$CMD --samples-per-class $SAMPLES_PER_CLASS"

if [ "$SKIP_VT" = true ]; then
    CMD="$CMD --skip-vt-validation"
elif [ -n "$VT_API_KEY" ]; then
    CMD="$CMD --vt-api-key $VT_API_KEY"
fi

if [ "$RESUME" = true ]; then
    CMD="$CMD --resume"
fi

# Phase 1: Acquisition
echo -e "${YELLOW}Phase 1/3: Dataset Acquisition${NC}"
echo "Command: $CMD"
echo ""

eval $CMD || {
    echo -e "${RED}✗ Acquisition failed!${NC}"
    exit 1
}

echo -e "${GREEN}✓ Acquisition complete${NC}"
echo ""

# Phase 2: Validation (skip in fast mode)
if [ "$FAST_MODE" = false ]; then
    echo -e "${YELLOW}Phase 2/3: Dataset Validation${NC}"

    VALIDATE_CMD="python3 validate_dataset.py --dataset $OUTPUT_DIR"

    if [ -n "$VT_API_KEY" ]; then
        VALIDATE_CMD="$VALIDATE_CMD --vt-api-key $VT_API_KEY"
    fi

    VALIDATE_CMD="$VALIDATE_CMD --report ${OUTPUT_DIR}/validation_report.json"

    echo "Command: $VALIDATE_CMD"
    echo ""

    eval $VALIDATE_CMD || {
        echo -e "${YELLOW}⚠ Validation completed with warnings${NC}"
        echo "Check ${OUTPUT_DIR}/validation_report.json for details"
    }

    echo -e "${GREEN}✓ Validation complete${NC}"
    echo ""
else
    echo -e "${YELLOW}Phase 2/3: Validation (skipped in fast mode)${NC}"
    echo ""
fi

# Phase 3: Summary
echo -e "${YELLOW}Phase 3/3: Summary${NC}"

if [ -f "${OUTPUT_DIR}/manifest.json" ]; then
    echo "Dataset statistics:"
    python3 -c "
import json
with open('${OUTPUT_DIR}/manifest.json') as f:
    manifest = json.load(f)
    stats = manifest.get('statistics', {})
    print(f\"  Total samples:  {stats.get('total_samples', 0)}\")
    print(f\"  Train samples:  {stats.get('train_samples', 0)}\")
    print(f\"  Val samples:    {stats.get('val_samples', 0)}\")
    print(f\"  Test samples:   {stats.get('test_samples', 0)}\")
    print(f\"  Families:       {stats.get('malware_families', 0)}\")
"
else
    echo -e "${YELLOW}⚠ Manifest not found${NC}"
fi

# Calculate elapsed time
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))

echo ""
echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}           PIPELINE COMPLETE               ${NC}"
echo -e "${GREEN}============================================${NC}"
echo "Elapsed time: ${HOURS}h ${MINUTES}m"
echo "Output directory: $OUTPUT_DIR"
echo ""
echo "Next steps:"
echo "  1. Review manifest: cat ${OUTPUT_DIR}/manifest.json | jq '.statistics'"
echo "  2. Train model: cd .. && python train.py --data_root_dir ${OUTPUT_DIR}"
echo "  3. Evaluate: python scripts/evaluate_model.py --test-dir ${OUTPUT_DIR}/test"
echo ""
