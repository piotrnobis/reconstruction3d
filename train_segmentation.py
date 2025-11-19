import os
import logging
from pathlib import Path
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet50, deeplabv3_resnet101, fcn_resnet50, fcn_resnet101
from PIL import Image
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from torch.amp import autocast, GradScaler

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path):
    """Load configuration from YAML file"""
    # Default config path if not provided
    if config_path is None:
        config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'config', 'segmentation', 'train_config.yaml'))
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


class SegDataset(Dataset):
    def __init__(self, index_files, dataset_dir, mask_dir, datatype, mask_datatype, use_subfolders=True, image_transform=None, mask_transform=None):
        # index_files should be a list of tuples: [(index_file_path, subfolder_name), ...] for subfolder mode
        # or a list of index_file_paths for flat mode
        self.dataset_dir = Path(dataset_dir)
        self.mask_dir = Path(mask_dir)
        self.datatype = datatype
        self.mask_datatype = mask_datatype
        self.use_subfolders = use_subfolders
        self.image_transform = image_transform
        self.mask_transform = mask_transform
        
        # Determine file extensions
        self.image_extension = ".pt" if datatype == "pt" else ".jpeg"
        self.mask_extension = ".pt" if mask_datatype == "pt" else ".png"
        
        # Load and combine all index files
        self.image_data = []  # List of tuples: (image_stem, subfolder_name or None)
        
        if use_subfolders:
            # Subfolder mode (detection style): index_files = [(file_path, subfolder_name), ...]
            for index_file, subfolder_name in index_files:
                if Path(index_file).exists():
                    with open(index_file, "r") as f:
                        stems = [line.strip() for line in f if line.strip()]
                        for stem in stems:
                            self.image_data.append((stem, subfolder_name))
                    logger.info(f"Loaded {len(stems)} stems from {Path(index_file).name} -> {subfolder_name}/")
                else:
                    logger.warning(f"Index file not found: {index_file}")
        else:
            # Flat mode (segmentation style): index_files = [file_path, ...]
            for index_file in index_files:
                if Path(index_file).exists():
                    with open(index_file, "r") as f:
                        stems = [line.strip() for line in f if line.strip()]
                        for stem in stems:
                            self.image_data.append((stem, None))
                    logger.info(f"Loaded {len(stems)} stems from {Path(index_file).name}")
                else:
                    logger.warning(f"Index file not found: {index_file}")
        
        logger.info(f"Total dataset size: {len(self.image_data)} images")
        logger.info(f"Using subfolder structure: {use_subfolders}")
        logger.info(f"Using image extension: {self.image_extension}")
        logger.info(f"Using mask extension: {self.mask_extension}")

    def __len__(self):
        return len(self.image_data)

    def __getitem__(self, idx):
        img_stem, subfolder_name = self.image_data[idx]
        
        # Construct full paths based on whether we use subfolders
        if self.use_subfolders and subfolder_name:
            img_path = self.dataset_dir / subfolder_name / f"{img_stem}{self.image_extension}"
            mask_path = self.mask_dir / subfolder_name / f"{img_stem}{self.mask_extension}"
        else:
            img_path = self.dataset_dir / f"{img_stem}{self.image_extension}"
            mask_path = self.mask_dir / f"{img_stem}{self.mask_extension}"
        
        # Load image based on datatype
        if self.datatype == "pt":
            image = torch.load(img_path, weights_only=True)
        else:  # png, jpeg, jpg - PIL handles all image formats
            image = Image.open(img_path).convert("RGB")
            if self.image_transform:
                image = self.image_transform(image)
        
        # Load mask based on mask_datatype
        if self.mask_datatype == "pt":
            mask = torch.load(mask_path, weights_only=True)
        else:  # png, jpeg, jpg - PIL handles all image formats
            mask = Image.open(mask_path).convert("L")  # Grayscale
            
            if self.mask_transform:
                mask = self.mask_transform(mask)
            else:
                mask = torch.from_numpy(np.array(mask)).long()

        return image, mask


def create_transforms(image_size, datatype, mask_datatype):
    """Create image and mask transformations based on data types"""
    
    if datatype == "pt":
        image_transform = None
    elif datatype in ["png", "jpeg", "jpg"]:
        image_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        raise ValueError(f"Unsupported image datatype: {datatype}")
    
    # Mask transforms based on mask_datatype
    if mask_datatype == "pt":
        mask_transform = None
    elif mask_datatype in ["png", "jpeg", "jpg"]:
        mask_transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=Image.NEAREST),  # Use NEAREST for masks
            transforms.Lambda(lambda x: torch.from_numpy(np.array(x)).long())
        ])
    else:
        raise ValueError(f"Unsupported mask datatype: {mask_datatype}")
    
    return image_transform, mask_transform


def create_dataset(split_name, split_dir, dataset_dir, mask_dir, datatype, mask_datatype, image_transform, mask_transform):
    """Helper function to create a dataset for a specific split"""
    # For segmentation, use unified index files (train_index.txt, val_index.txt, test_index.txt)
    # without subfolder structure
    index_files = [split_dir / f"{split_name}_index.txt"]
    
    return SegDataset(
        index_files=index_files,
        dataset_dir=dataset_dir,
        mask_dir=mask_dir,
        datatype=datatype,
        mask_datatype=mask_datatype,
        use_subfolders=False,  # Segmentation uses flat structure
        image_transform=image_transform,
        mask_transform=mask_transform
    )


def initialize_datasets_and_dataloaders(args):
    """Initialize datasets and dataloaders for train, validation, and test splits"""
    
    # Determine datatypes based on dataset directory names
    datatype = "pt" if args.dataset_dir.endswith("_pt") or "/pt/" in args.dataset_dir else "jpeg"
    mask_datatype = "pt" if args.mask_dir.endswith("_pt") or "/pt/" in args.mask_dir else "png"
    
    logger.info(f"Auto-detected image datatype: {datatype}")
    logger.info(f"Auto-detected mask datatype: {mask_datatype}")
    
    image_transform, mask_transform = create_transforms(tuple(args.image_size), datatype, mask_datatype)
    
    # Define split file paths - at the same level as dataset_dir, in "split" folder
    dataset_dir_path = Path(args.dataset_dir)
    split_dir = dataset_dir_path.parent / "split"
    
    logger.info(f"Looking for split files in: {split_dir}")
    
    # Create datasets for each split
    datasets = {
        split: create_dataset(
            split_name=split,
            split_dir=split_dir,
            dataset_dir=args.dataset_dir,
            mask_dir=args.mask_dir,
            datatype=datatype,
            mask_datatype=mask_datatype,
            image_transform=image_transform,
            mask_transform=mask_transform
        )
        for split in ["train", "val", "test"]
    }
    
    # Create dataloaders
    dataloaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            drop_last=True  # Drop last incomplete batch to avoid batch_size=1 issues
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0)
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0)
        ),
    }
    
    dataset_sizes = {split: len(dataset) for split, dataset in datasets.items()}
    
    return dataloaders, dataset_sizes


def calculate_segmentation_metrics(outputs, masks, num_classes):
    """Calculate pixel accuracy, mean IoU, and per-class recall for segmentation"""
    # Get predictions
    preds = torch.argmax(outputs, dim=1)
    
    # Pixel accuracy
    correct_pixels = (preds == masks).sum().item()
    total_pixels = masks.numel()
    pixel_accuracy = correct_pixels / total_pixels
    
    # Per-class metrics
    class_ious = []
    class_recalls = []
    
    for class_id in range(num_classes):
        # True positives, false positives, false negatives for this class
        pred_class = (preds == class_id)
        true_class = (masks == class_id)
        
        tp = (pred_class & true_class).sum().item()
        fp = (pred_class & ~true_class).sum().item()
        fn = (~pred_class & true_class).sum().item()
        
        # IoU (Intersection over Union)
        if tp + fp + fn > 0:
            iou = tp / (tp + fp + fn)
        else:
            iou = 0.0
        class_ious.append(iou)
        
        # Recall (Sensitivity)
        if tp + fn > 0:
            recall = tp / (tp + fn)
        else:
            recall = 0.0
        class_recalls.append(recall)
    
    mean_iou = sum(class_ious) / len(class_ious)
    mean_recall = sum(class_recalls) / len(class_recalls)
    
    return pixel_accuracy, mean_iou, mean_recall, class_ious, class_recalls


def train_model(model, criterion, optimizer, dataloaders, dataset_sizes, num_epochs, device, writer, num_classes):
    """Training loop with train/val phases and mixed precision"""
    # Initialize mixed precision scaler
    scaler = GradScaler('cuda')
    torch.backends.cudnn.benchmark = True
    
    best_model_wts = model.state_dict()
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        logger.info(f"Epoch {epoch+1}/{num_epochs}")
        logger.info("-" * 10)
        
        # Each epoch has a training and validation phase
        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
                logger.info("Training Phase")
            else:
                model.eval()
                logger.info("Validation Phase")
            
            running_loss = 0.0
            total_samples = 0
            running_pixel_acc = 0.0
            running_mean_iou = 0.0
            running_mean_recall = 0.0
            
            for batch_idx, (images, masks) in enumerate(dataloaders[phase]):
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                total_samples += images.size(0)
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == "train"):
                    # Use mixed precision for forward pass
                    with autocast(device_type='cuda'):
                        outputs = model(images)['out']  # DeepLabV3 returns dict with 'out' key
                        loss = criterion(outputs, masks)
                    
                    if phase == "train":
                        # Backward pass with mixed precision
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                
                running_loss += loss.item() * images.size(0)
                
                # Calculate segmentation metrics
                pixel_acc, mean_iou, mean_recall, _, _ = calculate_segmentation_metrics(
                    outputs, masks, num_classes
                )
                running_pixel_acc += pixel_acc * images.size(0)
                running_mean_iou += mean_iou * images.size(0)
                running_mean_recall += mean_recall * images.size(0)
                
                # Log every 10 batches during training
                if phase == "train" and batch_idx % 10 == 0:
                    logger.info(
                        f"Batch {batch_idx}/{len(dataloaders[phase])} - "
                        f"Loss: {loss.item():.4f}, "
                        f"Pixel Acc: {pixel_acc:.4f}, "
                        f"Mean IoU: {mean_iou:.4f}, "
                        f"Mean Recall: {mean_recall:.4f}"
                    )
            
            # Calculate epoch metrics
            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_pixel_acc = running_pixel_acc / dataset_sizes[phase]
            epoch_mean_iou = running_mean_iou / dataset_sizes[phase]
            epoch_mean_recall = running_mean_recall / dataset_sizes[phase]
            
            logger.info(
                f"{phase} - Loss: {epoch_loss:.4f}, "
                f"Pixel Acc: {epoch_pixel_acc:.4f}, "
                f"Mean IoU: {epoch_mean_iou:.4f}, "
                f"Mean Recall: {epoch_mean_recall:.4f}"
            )
            
            # Log to TensorBoard
            writer.add_scalar(f"Loss/{phase}", epoch_loss, epoch)
            writer.add_scalar(f"PixelAccuracy/{phase}", epoch_pixel_acc, epoch)
            writer.add_scalar(f"MeanIoU/{phase}", epoch_mean_iou, epoch)
            writer.add_scalar(f"MeanRecall/{phase}", epoch_mean_recall, epoch)
            
            # Save best model based on validation loss
            if phase == "val" and epoch_loss < best_loss:
                best_loss = epoch_loss
                best_model_wts = model.state_dict()
                logger.info(f"New best model saved with validation loss: {best_loss:.4f}")
        
        logger.info(f"End of epoch {epoch+1}/{num_epochs}")
    
    # Load best model weights
    model.load_state_dict(best_model_wts)
    logger.info(f"Training completed. Best validation loss: {best_loss:.4f}")
    return model


def evaluate_on_test(model, criterion, dataloader, dataset_size, writer, device, num_classes):
    """Evaluate model on test set and log detailed metrics"""
    model.eval()
    running_loss = 0.0
    running_pixel_acc = 0.0
    running_mean_iou = 0.0
    running_mean_recall = 0.0
    all_class_ious = []
    all_class_recalls = []
    
    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            
            outputs = model(images)['out']
            loss = criterion(outputs, masks)
            
            running_loss += loss.item() * images.size(0)
            
            # Calculate metrics
            pixel_acc, mean_iou, mean_recall, class_ious, class_recalls = calculate_segmentation_metrics(
                outputs, masks, num_classes
            )
            running_pixel_acc += pixel_acc * images.size(0)
            running_mean_iou += mean_iou * images.size(0)
            running_mean_recall += mean_recall * images.size(0)
            all_class_ious.append(class_ious)
            all_class_recalls.append(class_recalls)
    
    test_loss = running_loss / dataset_size
    test_pixel_acc = running_pixel_acc / dataset_size
    test_mean_iou = running_mean_iou / dataset_size
    test_mean_recall = running_mean_recall / dataset_size
    
    # Average per-class metrics across all batches
    avg_class_ious = [sum(class_metrics[i] for class_metrics in all_class_ious) / len(all_class_ious) 
                      for i in range(num_classes)]
    avg_class_recalls = [sum(class_metrics[i] for class_metrics in all_class_recalls) / len(all_class_recalls) 
                         for i in range(num_classes)]
    
    logger.info(
        f"Test Results - Loss: {test_loss:.4f}, "
        f"Pixel Acc: {test_pixel_acc:.4f}, "
        f"Mean IoU: {test_mean_iou:.4f}, "
        f"Mean Recall: {test_mean_recall:.4f}"
    )
    
    # Log per-class metrics
    for i in range(num_classes):
        logger.info(f"Class {i} - IoU: {avg_class_ious[i]:.4f}, Recall: {avg_class_recalls[i]:.4f}")
    
    # Create detailed test metrics table
    class_metrics_text = "\n".join([
        f"| Class {i} | {avg_class_ious[i]:.4f} | {avg_class_recalls[i]:.4f} |"
        for i in range(num_classes)
    ])
    
    writer.add_text(
        "Test Metrics",
        f"""
    | Metric         | Value  |
    |----------------|--------|
    | Loss           | {test_loss:.4f} |
    | Pixel Accuracy | {test_pixel_acc:.4f} |
    | Mean IoU       | {test_mean_iou:.4f} |
    | Mean Recall    | {test_mean_recall:.4f} |

    **Per-Class Metrics:**
    | Class | IoU | Recall |
    |-------|-----|--------|
    {class_metrics_text}
    """,
        global_step=0
    )

def get_model_name_from_checkpoint(checkpoint_path):
    """Extract model name from checkpoint filename"""
    base = os.path.basename(checkpoint_path)
    supported_models = ["deeplabv3_resnet50", "deeplabv3_resnet101", "fcn_resnet50", "fcn_resnet101"]
    
    for model_name in supported_models:
        if model_name in base:
            return model_name
    
    raise ValueError(f"Could not determine model name from checkpoint filename: {base}")


def create_segmentation_model(model_type, num_classes=3):
    """Create segmentation model based on type"""
    model_creators = {
        "deeplabv3_resnet50": lambda: deeplabv3_resnet50(pretrained=True),
        "deeplabv3_resnet101": lambda: deeplabv3_resnet101(pretrained=True),
        "fcn_resnet50": lambda: fcn_resnet50(pretrained=True),
        "fcn_resnet101": lambda: fcn_resnet101(pretrained=True),
    }
    
    if model_type not in model_creators:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model = model_creators[model_type]()
    
    # Modify classifier for custom number of classes
    if num_classes != 21:  # 21 is the default for COCO+VOC
        in_features = model.classifier[-1].in_channels
        model.classifier[-1] = nn.Conv2d(in_features, num_classes, kernel_size=1)
        
        # Also update the auxiliary classifier if it exists
        if hasattr(model, 'aux_classifier') and model.aux_classifier is not None:
            aux_in_features = model.aux_classifier[-1].in_channels
            model.aux_classifier[-1] = nn.Conv2d(aux_in_features, num_classes, kernel_size=1)
    
    return model

def main():
    # Load configuration
    # Always resolve config path relative to script location
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'config', 'segmentation', 'train_config.yaml'))
    config_dict = load_config(config_path)
    args = Config(config_dict)
    
    # Set random seed for reproducibility
    torch.manual_seed(args.random_seed)
    
    # Device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create output directories
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.logs_dir).mkdir(parents=True, exist_ok=True)
    
    # Determine datatypes (same logic as in initialize_datasets_and_dataloaders)
    datatype = "pt" if args.dataset_dir.endswith("_pt") or "/pt/" in args.dataset_dir else "jpeg"
    mask_datatype = "pt" if args.mask_dir.endswith("_pt") or "/pt/" in args.mask_dir else "png"
    
    # Initialize datasets and dataloaders
    dataloaders, dataset_sizes = initialize_datasets_and_dataloaders(args)
    logger.info(f"Dataset sizes: {dataset_sizes}")
    logger.info(f"Using image datatype: {datatype}")
    logger.info(f"Using mask datatype: {mask_datatype}")
    
    # Model - Use unified model creation function
    model_id = get_model_name_from_checkpoint(args.model_name)
    model = create_segmentation_model(model_id, num_classes=args.num_classes)
    model = model.to(device)
    logger.info(f"Using model: {model_id}")
    logger.info(f"Model initialized with {args.num_classes} classes")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=str(Path(args.logs_dir) / args.model_name))

    # Train the model
    logger.info("Starting training...")
    trained_model = train_model(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        dataloaders=dataloaders,
        dataset_sizes=dataset_sizes,
        num_epochs=args.num_epochs,
        device=device,
        writer=writer,
        num_classes=args.num_classes
    )
    
    # Save the model
    model_path = Path(args.output_dir) / f"segmentation_{args.model_name}_best.pth"
    torch.save(trained_model.state_dict(), model_path)
    logger.info(f"Model saved to {model_path}")
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    evaluate_on_test(trained_model, criterion, dataloaders["test"], dataset_sizes["test"], writer, device, args.num_classes)
    
    writer.close()
    logger.info("Training completed!")


if __name__ == "__main__":
    main()