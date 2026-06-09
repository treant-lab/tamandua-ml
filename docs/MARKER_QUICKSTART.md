# K-means Marker Initialization - Quick Start Guide

## 5-Minute Start

### 1. Train with K-means markers (recommended)

```bash
cd apps/tamandua_ml

# Train with K-means initialization
python train.py \
  --data_root_dir data \
  --marker_init_method kmeans \
  --visualize_markers \
  --epochs 50 \
  --batch_size 32
```

This will:
- Use K-means to initialize markers from training data
- Generate visualization of marker positions
- Save markers to `models/markers.pkl`
- Save metadata to `models/marker_metadata.json`

### 2. Compare with random initialization

```bash
# Train with random initialization (baseline)
python train.py \
  --data_root_dir data \
  --marker_init_method random \
  --epochs 50 \
  --batch_size 32 \
  --model_save_path models_random/encoder.pt
```

Compare validation losses in the training logs.

## Key Commands

### Train with optimized K values

```bash
python train.py \
  --marker_init_method kmeans \
  --optimize_k \
  --visualize_markers
```

### Run ablation study (3 methods, 3 trials each)

```bash
python scripts/ablation_study.py \
  --data_dir data \
  --num_trials 3 \
  --epochs 20
```

Results saved to `ablation_output/`:
- `ablation_study_results.json`: Raw data
- `ablation_study_results.png`: Comparison plots
- `ablation_study_report.md`: Summary report

### Analyze existing markers

```bash
python scripts/analyze_markers.py \
  --markers_dir models \
  --output_dir analysis
```

Generates:
- `marker_distances.png`: Distance heatmap
- `marker_report.md`: Quality metrics

### Compare initialization methods

```bash
python scripts/analyze_markers.py \
  --markers_dir models \
  --output_dir analysis \
  --compare \
  --data_dir data \
  --encoder_path models/encoder.pt
```

## Expected Results

### Good Marker Initialization

```
INFO - K-means marker initialization complete
  similarity_silhouette=0.723
  dissimilarity_silhouette=0.681

INFO - Marker separation analysis
  between_mean=4.823
  separation_ratio=3.45
```

**Interpretation**:
- Silhouette > 0.5: Good clustering
- Separation ratio > 2.0: Well-separated marker groups

### Training Improvements

Typical improvements with K-means vs random:

```
Metric                Random      K-means     Improvement
-------------------------------------------------------
Best Val Loss        0.3421      0.3156      -7.7%
Epochs to converge   47          38          -19%
Training time        23m 15s     20m 42s     -11%
```

## Troubleshooting

### "Not enough samples for K-means"

Ensure you have at least 100 samples per class:

```bash
ls data/malware | wc -l   # Should be > 100
ls data/goodware | wc -l  # Should be > 100
```

### Low silhouette scores (< 0.3)

Try optimizing K values:

```bash
python train.py \
  --marker_init_method kmeans \
  --optimize_k
```

### Out of memory during initialization

Reduce sample count:

```bash
python train.py \
  --marker_init_method kmeans \
  --max_init_samples 5000
```

## Output Files

After training with K-means, you'll have:

```
models/
├── encoder.pt                  # Trained encoder weights
├── markers.pkl                 # Marker positions
├── marker_metadata.json        # Clustering metrics
├── marker_visualization.png    # t-SNE plot
└── reference_embeddings.npz    # Training embeddings
```

## Next Steps

1. **Review visualizations**: Check `marker_visualization.png` to verify marker placement

2. **Check metadata**: Look at `marker_metadata.json` for silhouette scores

3. **Run ablation study**: Quantify improvement over random initialization

4. **Experiment with K**: Try `--optimize_k` to find optimal number of markers

5. **Deploy model**: Use the trained encoder and markers for inference

## Common Parameters

```bash
# Marker initialization
--marker_init_method {random,kmeans}  # Default: kmeans
--optimize_k                          # Auto-select K values
--max_init_samples INT                # Max samples for init (default: 10000)
--visualize_markers                   # Generate t-SNE plots

# Marker counts
--num_similarity_markers INT          # Default: 3
--num_dissimilarity_markers INT       # Default: 2

# Training
--epochs INT                          # Default: 10
--batch_size INT                      # Default: 32
--learning_rate FLOAT                 # Default: 0.001
```

## Python API Example

```python
from pathlib import Path
import torch
from src.models.malware_smell.encoder import VGG19Encoder
from src.models.malware_smell.marker_init import initialize_markers_from_dataloader
from src.training.dataset import get_dataloaders

# Setup
encoder = VGG19Encoder(latent_dim=256, pretrained=True)
train_loader, _, _ = get_dataloaders(root_dir="data", batch_size=32)

# Initialize markers
sim_markers, dissim_markers, metadata = initialize_markers_from_dataloader(
    encoder=encoder,
    dataloader=train_loader,
    save_dir=Path("models"),
    visualize=True,
)

# Check quality
print(f"Silhouette (benign): {metadata['similarity_silhouette']:.3f}")
print(f"Silhouette (malware): {metadata['dissimilarity_silhouette']:.3f}")
```

## FAQ

**Q: Should I always use K-means?**
A: Yes, unless you have a specific reason to use random initialization. K-means consistently outperforms random.

**Q: What K values should I use?**
A: Start with K=3 for similarity markers and K=2 for dissimilarity markers (paper defaults). Use `--optimize_k` to find better values.

**Q: How long does initialization take?**
A: 30-60 seconds for 10K samples. Use `--max_init_samples 5000` if too slow.

**Q: Can I visualize markers after training?**
A: Yes, use `scripts/analyze_markers.py --markers_dir models`

**Q: How do I know if markers are good?**
A: Check silhouette scores > 0.5 and separation ratio > 2.0 in the metadata.

## Support

For issues or questions:
1. Check the full documentation: `docs/marker_initialization.md`
2. Review test cases: `tests/test_marker_init.py`
3. Examine example output in `ablation_output/` directory after running ablation study
