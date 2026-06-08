import os
import shutil
import random
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import sys

# Import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config

def split_dataset():
    """
    Splits the raw images in DATA_DIR/real and DATA_DIR/fake into
    train, val, and test splits inside SPLIT_DATA_DIR.
    """
    real_raw_dir = config.RAW_DIRS["real"]
    fake_raw_dir = config.RAW_DIRS["fake"]

    if not os.path.exists(real_raw_dir) or not os.path.exists(fake_raw_dir):
        print(f"Raw dataset folders not found. Real path: {real_raw_dir}, Fake path: {fake_raw_dir}")
        return False

    # Check if splits already exist and have images
    splits_exist = True
    for split in ["train", "val", "test"]:
        for cls in config.CLASSES:
            split_cls_dir = os.path.join(config.SPLIT_DATA_DIR, split, cls)
            if not os.path.exists(split_cls_dir) or len(os.listdir(split_cls_dir)) == 0:
                splits_exist = False
                break
        if not splits_exist:
            break

    if splits_exist:
        print("Dataset splits already exist. Skipping split execution.")
        return True

    print("Splitting dataset into train, val, and test partitions...")

    # Clear existing splits if partial
    if os.path.exists(config.SPLIT_DATA_DIR):
        shutil.rmtree(config.SPLIT_DATA_DIR)

    # Re-create split directories
    for split in ["train", "val", "test"]:
        for cls in config.CLASSES:
            os.makedirs(os.path.join(config.SPLIT_DATA_DIR, split, cls), exist_ok=True)

    for cls in config.CLASSES:
        raw_cls_dir = config.RAW_DIRS[cls]
        images = [f for f in os.listdir(raw_cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        random.shuffle(images)

        total_images = len(images)
        val_boundary = int(total_images * (1 - config.VAL_SPLIT - config.TEST_SPLIT))
        test_boundary = int(total_images * (1 - config.TEST_SPLIT))

        train_imgs = images[:val_boundary]
        val_imgs = images[val_boundary:test_boundary]
        test_imgs = images[test_boundary:]

        print(f"Class '{cls}': {total_images} total -> Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")

        # Copy files
        for img in train_imgs:
            shutil.copy(os.path.join(raw_cls_dir, img), os.path.join(config.SPLIT_DATA_DIR, "train", cls, img))
        for img in val_imgs:
            shutil.copy(os.path.join(raw_cls_dir, img), os.path.join(config.SPLIT_DATA_DIR, "val", cls, img))
        for img in test_imgs:
            shutil.copy(os.path.join(raw_cls_dir, img), os.path.join(config.SPLIT_DATA_DIR, "test", cls, img))

    print("Dataset splitting complete.")
    return True

def get_transforms():
    """
    Returns train and val/test transformations.
    Uses ImageNet standard normalizations.
    """
    train_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_test_transform

def get_dataloaders():
    """
    Splits the dataset and returns Train, Val, and Test DataLoaders.
    """
    # Ensure splits are made
    success = split_dataset()
    if not success:
        raise FileNotFoundError("Could not split dataset because raw data was missing.")

    train_transform, val_test_transform = get_transforms()

    # Create datasets
    train_dataset = datasets.ImageFolder(root=config.TRAIN_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=config.VAL_DIR, transform=val_test_transform)
    test_dataset = datasets.ImageFolder(root=config.TEST_DIR, transform=val_test_transform)

    # Create loaders
    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True
    )

    print(f"DataLoaders successfully configured.")
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | Test batches: {len(test_loader)}")
    
    return train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset

if __name__ == "__main__":
    # Test split and dataloader creation
    try:
        from src.download_sample_data import create_dataset
        create_dataset()
        train_l, val_l, test_l, _, _, _ = get_dataloaders()
        print("Success! Data loaders are working properly.")
    except Exception as e:
        print(f"Error during dataloader test: {e}")
