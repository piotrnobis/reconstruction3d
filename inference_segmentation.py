import argparse
import logging
import time
import os
from pathlib import Path
# yaml is only needed for full evaluation (config loading). Avoid requiring it
# for lightweight production inference import. We lazy-import inside load_config.
import torch
import torch.nn as nn
import numpy as np

# Optional tensorboard dependency: provide a lightweight fallback if not installed
try:
    from torch.utils.tensorboard import SummaryWriter as _TBWriter
except Exception:  # ModuleNotFoundError or other issues
    class _TBWriter:  # minimal stub
        def __init__(self, *args, **kwargs):
            pass
        def add_text(self, *args, **kwargs):
            pass
        def close(self):
            pass

# Always define create_writer (was previously only defined in except block)
def create_writer(log_dir: Path):
    """Return a SummaryWriter if tensorboard is available, else a no-op stub."""
    return _TBWriter(log_dir=str(log_dir))

# Delay importing training utilities until needed to avoid tensorboard dependency at import time.

logger = logging.getLogger(__name__)


def load_config(config_path):
    """Load configuration from YAML file (requires PyYAML)."""
    # Deferred import so that production-only use (run_production_inference) doesn't break
    try:
        import yaml  # type: ignore
    except ImportError as e:
        raise ImportError("PyYAML not installed. Install with 'pip install PyYAML' to use evaluation mode.") from e
    if config_path is None:
        config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'config', 'segmentation', 'inference_config.yaml'))
    else:
        config_path = os.path.abspath(config_path)
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


class Config:
    """Configuration class to convert dict to object with attribute access"""
    def __init__(self, config_dict):
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

class ProductionDataset(torch.utils.data.Dataset):
    """Dataset for production inference on JPEG/PNG images only."""
    def __init__(self, input_dir, image_transform=None):
        self.input_dir = Path(input_dir)
        self.image_transform = image_transform
        extensions = ["*.jpg", "*.jpeg", "*.png"]
        self.image_paths = []
        for ext in extensions:
            self.image_paths.extend(list(self.input_dir.glob(ext)))
        logger.info(f"Found {len(self.image_paths)} images in {input_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        from PIL import Image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        if self.image_transform:
            image = self.image_transform(image)
        return image, str(img_path)

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="/var/data_8e7d/umkarton_datasets/semantic_segmentation/data/pt/input",
        help="Directory containing preprocessed images"
    )
    parser.add_argument(
        "--mask-dir",
        type=str,
        default="/var/data_8e7d/umkarton_datasets/semantic_segmentation/data/pt/target",
        help="Directory containing mask images"
    )
    parser.add_argument(
        "--logs-dir",
        type=str,
        default="../logs/segmentation",
        help="Directory to save logs"
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=[512, 512],
        help="Image size (height width)"
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=3,
        help="Number of segmentation classes"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for inference"
    )
    parser.add_argument(
        "--num-workers", 
        type=int, 
        default=0,
        help="Number of workers for data loading"
    )
    parser.add_argument(
        "--checkpoint", type=str, default="models/semantic/segmentation_deeplabv3_resnet50_final_best.pth", help="Path to the model checkpoint (.pth or .engine) to load."
    )
    parser.add_argument(
        "--mode", type=str, choices=["evaluation", "production"], default="evaluation", help="Mode: evaluation (with masks) or production (inference only)"
    )
    parser.add_argument(
        "--input-dir", type=str, help="Directory containing input images for production mode"
    )
    parser.add_argument(
        "--output-dir", type=str, help="Directory to save output predictions for production mode"
    )
    return parser.parse_args()


def save_predictions_pytorch(predictions, output_dir):
    """Save PyTorch predictions as segmentation masks"""
    import numpy as np
    from PIL import Image
    
    for prediction, img_path in predictions:
        # prediction is already the class prediction
        img_name = Path(img_path).stem
        output_path = Path(output_dir) / f"{img_name}_prediction.png"
        
        # Convert to 8-bit image (multiply by 85 to make classes visible: 0->0, 1->85, 2->170)
        prediction_img = (prediction * 85).astype(np.uint8)
        Image.fromarray(prediction_img, mode='L').save(output_path)
        
    logger.info(f"Saved {len(predictions)} predictions to {output_dir}")

def run_production_inference(
    input_dir: str,
    output_dir: str,
    checkpoint: str,
    image_size=(512,512),
    num_classes: int = 3,
    batch_size: int = 1,
    num_workers: int = 0,
    logs_dir: str = 'logs/segmentation'
):
    """Run segmentation model inference on JPEG/PNG images in input_dir and write *_prediction.png masks.

    This is a lightweight wrapper for integration from other scripts.
    """
    from train_segmentation import (
        create_segmentation_model,
        get_model_name_from_checkpoint,
        create_transforms,
    )
    from torch.utils.data import DataLoader
    from PIL import Image

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_name = get_model_name_from_checkpoint(checkpoint)
    model = create_segmentation_model(model_name, num_classes=num_classes).to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt)
    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    writer = create_writer(Path(logs_dir) / f"{model_name}_production")
    img_tf, _ = create_transforms(tuple(image_size), 'jpeg', 'png')
    prod_ds = ProductionDataset(input_dir=input_dir, image_transform=img_tf)
    loader = DataLoader(prod_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, persistent_workers=(num_workers>0))
    predictions = []
    with torch.no_grad():
        for imgs, paths in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)['out']
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            for pred, p in zip(preds, paths):
                predictions.append((pred, p))
    save_predictions_pytorch(predictions, output_dir)
    writer.close()
    return [p for _, p in predictions]

def create_inference_dataset(dataset_dir, mask_dir, image_transform, mask_transform, mode="evaluation"):
    """Create dataset for inference restricted to JPEG/PNG images only."""
    if mode == "evaluation":
        # Import here to avoid pulling tensorboard dependency for production-only usage
        from train_segmentation import SegDataset
        dataset_path = Path(dataset_dir)
        split_dir = dataset_path.parent / "split"
        if (split_dir / "test_index.txt").exists():
            index_files = [split_dir / "test_index.txt"]
            use_subfolders = False
        else:
            umkarton_test = split_dir / "umkarton_test_index.txt"
            no_umkarton_test = split_dir / "no_umkarton_test_index.txt"
            if umkarton_test.exists() and no_umkarton_test.exists():
                index_files = [
                    (umkarton_test, "umkarton"),
                    (no_umkarton_test, "no_umkarton")
                ]
                use_subfolders = True
            else:
                raise FileNotFoundError(f"No test index files found in {split_dir}")
        return SegDataset(
            index_files=index_files,
            dataset_dir=dataset_dir,
            mask_dir=mask_dir,
            datatype='jpeg',
            mask_datatype='png',
            use_subfolders=use_subfolders,
            image_transform=image_transform,
            mask_transform=mask_transform
        )
    else:
        return ProductionDataset(
            input_dir=dataset_dir,
            image_transform=image_transform
        )


def main():
    # Load configuration
    # Always resolve config path relative to script location
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'config', 'segmentation', 'inference_config.yaml'))
    config_dict = load_config(config_path)
    args = Config(config_dict)
    from train_segmentation import (
        create_segmentation_model,
        get_model_name_from_checkpoint,
        calculate_segmentation_metrics,
        SegDataset,
        create_transforms,
    )
    # Validate arguments for production mode
    if args.mode == "production":
        if not args.input_dir:
            raise ValueError("--input-dir is required for production mode")
        if not args.output_dir:
            args.output_dir = "predictions"  # Default output directory
        os.makedirs(args.output_dir, exist_ok=True)
    # Fixed datatypes: only JPEG images, PNG masks
    if args.mode == "evaluation":
        dataset_dir = args.dataset_dir
        mask_dir = args.mask_dir
    else:
        dataset_dir = args.input_dir
        mask_dir = None
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model_name = get_model_name_from_checkpoint(args.checkpoint)
    logger.info(f"Using model: {model_name}")

    writer = create_writer(Path(args.logs_dir) / f"{model_name}")
    criterion = nn.CrossEntropyLoss()

    # Create transforms
    if args.mode == "evaluation":
        image_transform, mask_transform = create_transforms(
            tuple(args.image_size), 'jpeg', 'png'
        )
    else:
        image_transform, _ = create_transforms(
            tuple(args.image_size), 'jpeg', 'png'
        )
        mask_transform = None

    # Create dataset using our new inference dataset creation function
    test_dataset = create_inference_dataset(
        dataset_dir=dataset_dir,
        mask_dir=mask_dir,
        image_transform=image_transform,
        mask_transform=mask_transform,
        mode=args.mode
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, persistent_workers=(args.num_workers > 0)
    )
    
    dataset_size = len(test_dataset)
    logger.info(f"Test dataset size: {dataset_size}")

    # (Removed TensorRT path; only PyTorch inference retained)

    # PyTorch inference path
    model = create_segmentation_model(model_name.replace("_tensorrt", ""), num_classes=args.num_classes).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint)
    logger.info(f"Loaded model weights from {args.checkpoint}")

    model.eval()
    total_time = 0.0
    total_samples = 0
    with torch.no_grad():
        for data in test_loader:
            if args.mode == "evaluation":
                inputs, _ = data
            else:
                inputs, _ = data
            inputs = inputs.to(device)
            start_time = time.time()
            _ = model(inputs)['out']
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end_time = time.time()
            total_time += end_time - start_time
            total_samples += inputs.size(0)

    avg_time_per_image = total_time / total_samples if total_samples > 0 else 0.0
    logger.info(f"Total inference time: {total_time:.4f} s for {total_samples} images")
    logger.info(f"Average inference time per image: {avg_time_per_image:.6f} s")
    writer.add_text(
        "Inference/Timing",
        f"Total time: {total_time:.4f} s\n"
        f"Images: {total_samples}\n"
        f"Avg time/image: {avg_time_per_image:.6f} s",
        global_step=0
    )

    # Single image timing
    single_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, persistent_workers=(args.num_workers > 0)
    )

    if torch.cuda.is_available():
        for _ in range(5):
            for data in single_loader:
                if args.mode == "evaluation":
                    inputs, _ = data
                else:
                    inputs, _ = data
                _ = model(inputs.to(device))['out']
            break

    with torch.no_grad():
        for data in single_loader:
            if args.mode == "evaluation":
                inputs, _ = data
            else:
                inputs, _ = data
            inputs = inputs.to(device)
            start_time = time.time()
            _ = model(inputs)['out']
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end_time = time.time()
            single_image_time = end_time - start_time
            logger.info(f"Inference time for 1 image: {single_image_time:.6f} s")
            writer.add_text(
                "Inference/SingleImageTiming",
                f"Inference time for 1 image: {single_image_time:.6f} s",
                global_step=0
            )
            break

    # Run evaluation or save predictions based on mode
    if args.mode == "evaluation":
        # Evaluate on test set using the original function from train_segmentation
        running_loss = 0.0
        running_pixel_acc = 0.0
        running_mean_iou = 0.0
        running_mean_recall = 0.0
        all_class_ious = []
        all_class_recalls = []

        with torch.no_grad():
            for images, masks in test_loader:
                images = images.to(device)
                masks = masks.to(device)
                
                outputs = model(images)['out']
                loss = criterion(outputs, masks)
                
                pixel_acc, mean_iou, mean_recall, class_ious, class_recalls = calculate_segmentation_metrics(
                    outputs, masks, args.num_classes
                )
                
                running_loss += loss.item()
                running_pixel_acc += pixel_acc
                running_mean_iou += mean_iou
                running_mean_recall += mean_recall
                all_class_ious.append(class_ious)
                all_class_recalls.append(class_recalls)

        test_loss = running_loss / dataset_size
        test_pixel_acc = running_pixel_acc / dataset_size
        test_mean_iou = running_mean_iou / dataset_size
        test_mean_recall = running_mean_recall / dataset_size
        
        avg_class_ious = [sum(class_metrics[i] for class_metrics in all_class_ious) / len(all_class_ious) 
                          for i in range(args.num_classes)]
        avg_class_recalls = [sum(class_metrics[i] for class_metrics in all_class_recalls) / len(all_class_recalls) 
                             for i in range(args.num_classes)]

        logger.info(
            f"[PyTorch] Test Loss: {test_loss:.4f} Pixel Acc: {test_pixel_acc:.4f} Mean IoU: {test_mean_iou:.4f} Mean Recall: {test_mean_recall:.4f}"
        )
        
        # Log detailed metrics
        metrics_table = f"""
        | Metric       | Value  |
        |--------------|--------|
        | Loss         | {test_loss:.4f} |
        | Pixel Acc    | {test_pixel_acc:.4f} |
        | Mean IoU     | {test_mean_iou:.4f} |
        | Mean Recall  | {test_mean_recall:.4f} |
        """
        
        for i in range(args.num_classes):
            metrics_table += f"| Class {i} IoU  | {avg_class_ious[i]:.4f} |\n"
            metrics_table += f"| Class {i} Recall | {avg_class_recalls[i]:.4f} |\n"
        
        writer.add_text("Test Metrics (PyTorch)", metrics_table, global_step=0)
    else:
        # Production mode - generate and save predictions
        production_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, persistent_workers=(args.num_workers > 0)
        )
        
        predictions = []
        logger.info(f"Generating predictions for {dataset_size} images")
        
        with torch.no_grad():
            for data in production_loader:
                img, img_path = data
                img_path = img_path[0]  # Get the first (and only) path from batch
                
                img = img.to(device)
                outputs = model(img)['out']
                prediction = torch.argmax(outputs, dim=1).cpu().numpy()[0]
                predictions.append((prediction, img_path))
        
        # Save predictions
        logger.info(f"Saving predictions to {args.output_dir}")
        save_predictions_pytorch(predictions, args.output_dir)

    writer.close()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
