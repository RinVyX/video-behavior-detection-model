
import os
import shutil
import random
from pathlib import Path
import csv
from sklearn.model_selection import train_test_split
import numpy as np

def create_dataset_splits(dataset_root, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_seed=42):
    """
    Automatically split video dataset into train/validation/test sets

    Args:
        dataset_root (str): Path to root directory containing behavior folders
        train_ratio (float): Proportion for training set
        val_ratio (float): Proportion for validation set  
        test_ratio (float): Proportion for test set
        random_seed (int): Random seed for reproducibility

    Returns:
        dict: Summary statistics of the split
    """

    random.seed(random_seed)
    np.random.seed(random_seed)

    # Validate ratios
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.001:
        raise ValueError("Ratios must sum to 1.0")

    dataset_path = Path(dataset_root)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset root {dataset_root} does not exist")

    # Create output directories
    output_dirs = {
        'train': dataset_path / 'splits' / 'train',
        'val': dataset_path / 'splits' / 'val', 
        'test': dataset_path / 'splits' / 'test'
    }

    for split_dir in output_dirs.values():
        split_dir.mkdir(parents=True, exist_ok=True)

    # Get all behavior folders
    behavior_folders = [f for f in dataset_path.iterdir() 
                       if f.is_dir() and f.name != 'splits']

    if not behavior_folders:
        raise ValueError("No behavior folders found in dataset root")

    split_summary = {}
    all_videos_info = []

    print(f"Found {len(behavior_folders)} behavior classes:")

    for behavior_folder in behavior_folders:
        behavior_name = behavior_folder.name
        print(f"  - {behavior_name}")

        # Create behavior subdirectories in splits
        for split_name, split_dir in output_dirs.items():
            (split_dir / behavior_name).mkdir(exist_ok=True)

        # Get all video files
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'}
        video_files = [f for f in behavior_folder.iterdir() 
                      if f.suffix.lower() in video_extensions]

        if not video_files:
            print(f"    Warning: No video files found in {behavior_name}")
            continue

        print(f"    Found {len(video_files)} videos")

        # Shuffle videos
        random.shuffle(video_files)

        # Calculate split indices
        n_videos = len(video_files)
        n_train = int(n_videos * train_ratio)
        n_val = int(n_videos * val_ratio)
        n_test = n_videos - n_train - n_val

        # Split videos
        train_videos = video_files[:n_train]
        val_videos = video_files[n_train:n_train + n_val]
        test_videos = video_files[n_train + n_val:]

        splits = {
            'train': train_videos,
            'val': val_videos,
            'test': test_videos
        }

        # Copy videos to appropriate directories
        for split_name, videos in splits.items():
            split_behavior_dir = output_dirs[split_name] / behavior_name

            for video_file in videos:
                dest_path = split_behavior_dir / video_file.name
                shutil.copy2(video_file, dest_path)

                # Track video info for CSV
                all_videos_info.append({
                    'video_path': str(dest_path.relative_to(dataset_path)),
                    'behavior': behavior_name,
                    'split': split_name,
                    'original_path': str(video_file.relative_to(dataset_path))
                })

        split_summary[behavior_name] = {
            'total': n_videos,
            'train': len(train_videos),
            'val': len(val_videos), 
            'test': len(test_videos)
        }

        print(f"    Split: {len(train_videos)} train, {len(val_videos)} val, {len(test_videos)} test")

    # Save split information to CSV
    csv_path = dataset_path / 'splits' / 'dataset_splits.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['video_path', 'behavior', 'split', 'original_path']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_videos_info)

    # Print summary
    print(f"\nDataset split complete!")
    print(f"Split information saved to: {csv_path}")
    print(f"\nSummary by behavior:")

    total_summary = {'total': 0, 'train': 0, 'val': 0, 'test': 0}

    for behavior, counts in split_summary.items():
        print(f"  {behavior}:")
        print(f"    Total: {counts['total']}")
        print(f"    Train: {counts['train']} ({counts['train']/counts['total']*100:.1f}%)")
        print(f"    Val: {counts['val']} ({counts['val']/counts['total']*100:.1f}%)")
        print(f"    Test: {counts['test']} ({counts['test']/counts['total']*100:.1f}%)")

        for key in total_summary:
            total_summary[key] += counts[key]

    print(f"\nOverall totals:")
    print(f"  Total videos: {total_summary['total']}")
    print(f"  Train: {total_summary['train']} ({total_summary['train']/total_summary['total']*100:.1f}%)")
    print(f"  Val: {total_summary['val']} ({total_summary['val']/total_summary['total']*100:.1f}%)")
    print(f"  Test: {total_summary['test']} ({total_summary['test']/total_summary['total']*100:.1f}%)")

    return split_summary


def verify_split_integrity(dataset_root):
    """
    Verify that the dataset split was performed correctly

    Args:
        dataset_root (str): Path to root directory containing splits

    Returns:
        bool: True if split is valid
    """

    dataset_path = Path(dataset_root)
    splits_path = dataset_path / 'splits'

    if not splits_path.exists():
        print("No splits directory found")
        return False

    # Check CSV file exists
    csv_path = splits_path / 'dataset_splits.csv'
    if not csv_path.exists():
        print("No dataset_splits.csv found")
        return False

    # Load and verify CSV
    import pandas as pd
    df = pd.read_csv(csv_path)

    print(f"CSV contains {len(df)} video records")
    print(f"Behaviors: {df['behavior'].nunique()} unique classes")
    print(f"Splits: {df['split'].value_counts().to_dict()}")

    # Verify all files exist
    missing_files = []
    for _, row in df.iterrows():
        file_path = dataset_path / row['video_path']
        if not file_path.exists():
            missing_files.append(str(file_path))

    if missing_files:
        print(f"Warning: {len(missing_files)} files are missing")
        for file in missing_files[:5]:  # Show first 5
            print(f"  - {file}")
        if len(missing_files) > 5:
            print(f"  ... and {len(missing_files) - 5} more")
        return False

    print("All video files verified to exist")
    return True


# Example usage
if __name__ == "__main__":
    # Example dataset structure:
    # /path/to/dataset/
    #   ├── eating/
    #   │   ├── video1.mp4
    #   │   ├── video2.mp4
    #   │   └── ...
    #   ├── sleeping/
    #   │   ├── video1.mp4
    #   │   └── ...
    #   └── playing/
    #       ├── video1.mp4
    #       └── ...

    dataset_root = "/path/to/your/animal/dataset"

    try:
        # Split dataset
        summary = create_dataset_splits(
            dataset_root=dataset_root,
            train_ratio=0.7,
            val_ratio=0.15, 
            test_ratio=0.15,
            random_seed=42
        )

        # Verify split
        verify_split_integrity(dataset_root)

    except Exception as e:
        print(f"Error: {e}")
