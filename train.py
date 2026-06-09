import argparse
import torch
import torch.optim as optim
from torchvision import transforms
import os
import logging
import json
from pathlib import Path

from src.models.malware_smell.encoder import VGG19Encoder
from src.models.malware_smell.markers import MarkerSet
from src.models.malware_smell.marker_init import initialize_markers_from_dataloader
from src.training.dataset import get_dataloaders
from src.training.trainer import create_trainer_from_config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Train the Malware-SMELL model.")

    # Data arguments
    parser.add_argument("--data_root_dir", type=str, default="data",
                        help="Root directory for malware/goodware samples.")
    parser.add_argument("--image_size", type=int, default=64,
                        help="Size (width and height) to resize binary images to.")
    parser.add_argument("--train_ratio", type=float, default=0.8,
                        help="Ratio of data for training set.")
    parser.add_argument("--val_ratio", type=float, default=0.1,
                        help="Ratio of data for validation set.")
    parser.add_argument("--test_ratio", type=float, default=0.1,
                        help="Ratio of data for test set.")

    # Model arguments
    parser.add_argument("--latent_dim", type=int, default=256,
                        help="Dimension of the latent space (and S-Space).")
    parser.add_argument("--num_similarity_markers", type=int, default=3,
                        help="Number of similarity markers in S-Space.")
    parser.add_argument("--num_dissimilarity_markers", type=int, default=2,
                        help="Number of dissimilarity markers in S-Space.")

    # Marker initialization arguments
    parser.add_argument("--marker_init_method", type=str, default="kmeans",
                        choices=["random", "kmeans"],
                        help="Marker initialization method: random or kmeans.")
    parser.add_argument("--optimize_k", action="store_true",
                        help="Optimize K values for markers using elbow/silhouette analysis.")
    parser.add_argument("--max_init_samples", type=int, default=10000,
                        help="Maximum samples to use for K-means marker initialization.")
    parser.add_argument("--visualize_markers", action="store_true",
                        help="Generate marker visualizations during initialization.")

    # Training arguments
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for data loaders.")
    parser.add_argument("--learning_rate", type=float, default=0.001,
                        help="Optimizer learning rate.")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of workers for data loading (0 for main process).")
    parser.add_argument("--model_save_path", type=str, default="models/malware_smell_model.pt",
                        help="Path to save the trained model.")
    parser.add_argument("--markers_save_path", type=str, default="models/malware_smell_markers.pkl",
                        help="Path to save the trained S-Space markers.")
    parser.add_argument("--log_interval", type=int, default=100,
                        help="How many batches to wait before logging training status.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")

    args = parser.parse_args()
    return args

def main():
    args = parse_args()

    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    logger.info("Training started with the following configuration:")
    logger.info(json.dumps(vars(args), indent=2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Data loaders
    # Transforms will handle resizing and converting to tensor.
    # Normalize is important for neural networks.
    data_transforms = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]) # Grayscale normalization
    ])

    train_loader, val_loader, _ = get_dataloaders(
        root_dir=args.data_root_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_ratio=args.train_ratio,
        validation_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        transform=data_transforms
    )
    logger.info(f"Data loaders created. Train batches: {len(train_loader)}, Validation batches: {len(val_loader)}")

    # Initialize encoder
    encoder = VGG19Encoder(latent_dim=args.latent_dim, pretrained=True).to(device)
    logger.info(f"VGG19Encoder initialized with latent_dim={args.latent_dim}")

    # Initialize MarkerSet
    marker_set = MarkerSet(
        latent_dim=args.latent_dim,
        num_similarity=args.num_similarity_markers,
        num_dissimilarity=args.num_dissimilarity_markers
    )
    logger.info(f"MarkerSet initialized.")

    # Initialize markers using chosen method
    model_save_dir = Path(args.model_save_path).parent
    model_save_dir.mkdir(parents=True, exist_ok=True)

    if args.marker_init_method == "kmeans":
        logger.info("Initializing markers using K-means clustering")

        similarity_markers, dissimilarity_markers, marker_metadata = initialize_markers_from_dataloader(
            encoder=encoder,
            dataloader=train_loader,
            save_dir=model_save_dir,
            num_similarity_markers=args.num_similarity_markers,
            num_dissimilarity_markers=args.num_dissimilarity_markers,
            max_samples=args.max_init_samples,
            optimize_k=args.optimize_k,
            visualize=args.visualize_markers,
            device=device,
        )

        marker_set.similarity_markers = similarity_markers
        marker_set.dissimilarity_markers = dissimilarity_markers

        logger.info(
            "K-means marker initialization complete",
            similarity_silhouette=marker_metadata.get("similarity_silhouette"),
            dissimilarity_silhouette=marker_metadata.get("dissimilarity_silhouette"),
        )
    else:
        logger.info("Initializing markers randomly")
        marker_set.initialize_random()

    # Create trainer configuration
    trainer_config = {
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "model_save_path": args.model_save_path,
        "markers_save_path": args.markers_save_path,
        "early_stopping_patience": 10,
        "scheduler_patience": 5,
        "contrastive_margin": 1.0,
    }

    # Trainer instance
    trainer = create_trainer_from_config(
        encoder=encoder,
        train_loader=train_loader,
        val_loader=val_loader,
        config=trainer_config,
        markers=marker_set,
    )

    logger.info(f"Trainer initialized with {args.marker_init_method} marker initialization")

    # Load existing model/markers if paths exist and are not training from scratch
    # trainer.load_model()
    # trainer.load_markers()

    # Run training
    trainer.train()

    logger.info("Training complete.")

if __name__ == "__main__":
    main()