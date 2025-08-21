
import cv2
import numpy as np
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.models import Model
import pickle
from sklearn.preprocessing import LabelEncoder
import json

class VideoPreprocessor:
    """
    Video preprocessing and feature extraction for animal behavior classification
    """

    def __init__(self, 
                 target_size=(224, 224),
                 max_frames=30,
                 frame_step=1,
                 feature_extractor='InceptionV3'):
        """
        Initialize video preprocessor

        Args:
            target_size (tuple): Target frame size (height, width)
            max_frames (int): Maximum number of frames to extract per video
            frame_step (int): Step size for frame sampling (1 = every frame)
            feature_extractor (str): Feature extraction model to use
        """

        self.target_size = target_size
        self.max_frames = max_frames
        self.frame_step = frame_step
        self.feature_extractor_name = feature_extractor

        # Initialize feature extraction model
        self._setup_feature_extractor()

        # Label encoder for behaviors
        self.label_encoder = LabelEncoder()
        self.behavior_classes = None

    def _setup_feature_extractor(self):
        """Setup pre-trained CNN for feature extraction"""

        if self.feature_extractor_name == 'InceptionV3':
            base_model = InceptionV3(
                weights='imagenet',
                include_top=False,
                pooling='avg',
                input_shape=(*self.target_size, 3)
            )
            self.feature_extractor = base_model
            self.feature_dim = 2048

        else:
            raise ValueError(f"Unsupported feature extractor: {self.feature_extractor_name}")

        print(f"Feature extractor initialized: {self.feature_extractor_name}")
        print(f"Feature dimension: {self.feature_dim}")

    def extract_frames(self, video_path, normalize=True):
        """
        Extract frames from video file

        Args:
            video_path (str): Path to video file
            normalize (bool): Whether to normalize pixel values

        Returns:
            numpy.ndarray: Array of frames (n_frames, height, width, channels)
        """

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        frames = []
        frame_count = 0

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # Sample frames based on step size
            if frame_count % self.frame_step == 0:
                # Resize frame
                frame = cv2.resize(frame, self.target_size)

                # Convert BGR to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Normalize if requested
                if normalize:
                    frame = frame.astype(np.float32) / 255.0

                frames.append(frame)

                # Stop if we have enough frames
                if len(frames) >= self.max_frames:
                    break

            frame_count += 1

        cap.release()

        if not frames:
            raise ValueError(f"No frames extracted from video: {video_path}")

        frames = np.array(frames)

        # Pad sequence if necessary
        if len(frames) < self.max_frames:
            padding_needed = self.max_frames - len(frames)
            # Repeat last frame for padding
            last_frame = frames[-1:] 
            padding = np.repeat(last_frame, padding_needed, axis=0)
            frames = np.concatenate([frames, padding], axis=0)

        return frames

    def extract_features_from_frames(self, frames):
        """
        Extract features from frames using pre-trained CNN

        Args:
            frames (numpy.ndarray): Array of frames

        Returns:
            numpy.ndarray: Feature vectors for each frame
        """

        # Preprocess frames for InceptionV3
        if self.feature_extractor_name == 'InceptionV3':
            # Convert to expected range for InceptionV3
            frames_processed = frames * 255.0
            frames_processed = preprocess_input(frames_processed)
        else:
            frames_processed = frames

        # Extract features
        features = self.feature_extractor.predict(frames_processed, verbose=0)

        return features

    def process_video(self, video_path):
        """
        Complete video processing pipeline

        Args:
            video_path (str): Path to video file

        Returns:
            dict: Dictionary containing frames and features
        """

        try:
            # Extract frames
            frames = self.extract_frames(video_path)

            # Extract features
            features = self.extract_features_from_frames(frames)

            return {
                'video_path': video_path,
                'frames': frames,
                'features': features,
                'n_frames': len(frames),
                'success': True,
                'error': None
            }

        except Exception as e:
            return {
                'video_path': video_path,
                'frames': None,
                'features': None,
                'n_frames': 0,
                'success': False,
                'error': str(e)
            }

    def process_dataset(self, csv_path, output_dir, save_features=True, save_frames=False):
        """
        Process entire dataset from CSV file

        Args:
            csv_path (str): Path to dataset CSV file
            output_dir (str): Directory to save processed data
            save_features (bool): Whether to save extracted features
            save_frames (bool): Whether to save extracted frames

        Returns:
            dict: Processing statistics
        """

        # Load dataset info
        df = pd.read_csv(csv_path)
        print(f"Processing dataset with {len(df)} videos")

        # Setup output directories
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        if save_features:
            features_dir = output_path / 'features'
            features_dir.mkdir(exist_ok=True)

        if save_frames:
            frames_dir = output_path / 'frames'
            frames_dir.mkdir(exist_ok=True)

        # Fit label encoder on all behaviors
        self.behavior_classes = sorted(df['behavior'].unique())
        self.label_encoder.fit(self.behavior_classes)

        print(f"Behavior classes: {self.behavior_classes}")

        # Process videos
        processed_data = []
        failed_videos = []

        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing videos"):
            video_info = self.process_video(row['video_path'])

            if video_info['success']:
                # Add metadata
                video_info['behavior'] = row['behavior']
                video_info['behavior_label'] = self.label_encoder.transform([row['behavior']])[0]
                video_info['split'] = row['split']

                # Save features if requested
                if save_features and video_info['features'] is not None:
                    feature_filename = f"{Path(row['video_path']).stem}_{row['split']}.npy"
                    feature_path = features_dir / feature_filename
                    np.save(feature_path, video_info['features'])
                    video_info['feature_path'] = str(feature_path)

                # Save frames if requested  
                if save_frames and video_info['frames'] is not None:
                    frames_filename = f"{Path(row['video_path']).stem}_{row['split']}.npy"
                    frames_path = frames_dir / frames_filename
                    np.save(frames_path, video_info['frames'])
                    video_info['frames_path'] = str(frames_path)

                # Remove large arrays from memory to save space
                if save_features:
                    video_info['features'] = None
                if save_frames:
                    video_info['frames'] = None

                processed_data.append(video_info)

            else:
                failed_videos.append(video_info)
                print(f"Failed to process {row['video_path']}: {video_info['error']}")

        # Save processing results
        results_file = output_path / 'processing_results.json'
        processing_stats = {
            'total_videos': len(df),
            'successful': len(processed_data),
            'failed': len(failed_videos),
            'behavior_classes': self.behavior_classes,
            'feature_dim': self.feature_dim,
            'max_frames': self.max_frames,
            'target_size': self.target_size,
            'feature_extractor': self.feature_extractor_name
        }

        with open(results_file, 'w') as f:
            json.dump(processing_stats, f, indent=2)

        # Save label encoder
        label_encoder_file = output_path / 'label_encoder.pkl'
        with open(label_encoder_file, 'wb') as f:
            pickle.dump(self.label_encoder, f)

        # Save processed data info
        processed_df = pd.DataFrame([
            {
                'video_path': item['video_path'],
                'behavior': item['behavior'],
                'behavior_label': item['behavior_label'],
                'split': item['split'],
                'n_frames': item['n_frames'],
                'feature_path': item.get('feature_path', ''),
                'frames_path': item.get('frames_path', '')
            }
            for item in processed_data
        ])

        processed_csv = output_path / 'processed_dataset.csv'
        processed_df.to_csv(processed_csv, index=False)

        print(f"\nProcessing complete!")
        print(f"Successful: {len(processed_data)}/{len(df)} videos")
        print(f"Failed: {len(failed_videos)} videos")
        print(f"Results saved to: {output_dir}")

        return processing_stats


def create_data_generators(processed_csv_path, features_dir, batch_size=32, 
                          sequence_length=None, augment=False):
    """
    Create data generators for training

    Args:
        processed_csv_path (str): Path to processed dataset CSV
        features_dir (str): Directory containing feature files
        batch_size (int): Batch size for training
        sequence_length (int): Length of sequences (None for full sequences)
        augment (bool): Whether to apply data augmentation

    Returns:
        dict: Data generators for train/val/test splits
    """

    df = pd.read_csv(processed_csv_path)

    # Load label encoder
    label_encoder_path = Path(processed_csv_path).parent / 'label_encoder.pkl'
    with open(label_encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)

    n_classes = len(label_encoder.classes_)

    def data_generator(split, shuffle=True):
        """Generator for specific data split"""

        split_df = df[df['split'] == split].copy()

        if shuffle:
            split_df = split_df.sample(frac=1).reset_index(drop=True)

        n_samples = len(split_df)
        n_batches = (n_samples + batch_size - 1) // batch_size

        while True:
            if shuffle:
                split_df = split_df.sample(frac=1).reset_index(drop=True)

            for batch_idx in range(n_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, n_samples)

                batch_df = split_df.iloc[start_idx:end_idx]

                batch_features = []
                batch_labels = []

                for _, row in batch_df.iterrows():
                    # Load features
                    feature_file = Path(features_dir) / f"{Path(row['video_path']).stem}_{row['split']}.npy"
                    features = np.load(feature_file)

                    # Truncate or pad sequence if needed
                    if sequence_length is not None:
                        if len(features) > sequence_length:
                            features = features[:sequence_length]
                        elif len(features) < sequence_length:
                            padding = np.zeros((sequence_length - len(features), features.shape[1]))
                            features = np.concatenate([features, padding], axis=0)

                    # Apply augmentation if requested
                    if augment and split == 'train':
                        # Simple augmentation: add small amount of noise
                        noise = np.random.normal(0, 0.01, features.shape)
                        features = features + noise

                    batch_features.append(features)

                    # One-hot encode label
                    label = np.zeros(n_classes)
                    label[row['behavior_label']] = 1
                    batch_labels.append(label)

                yield np.array(batch_features), np.array(batch_labels)

    generators = {
        'train': data_generator('train', shuffle=True),
        'val': data_generator('val', shuffle=False),
        'test': data_generator('test', shuffle=False)
    }

    # Calculate steps per epoch
    steps = {}
    for split in ['train', 'val', 'test']:
        n_samples = len(df[df['split'] == split])
        steps[f'{split}_steps'] = (n_samples + batch_size - 1) // batch_size

    return generators, steps, n_classes


# Example usage
if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = VideoPreprocessor(
        target_size=(224, 224),
        max_frames=30,
        frame_step=2,  # Sample every 2nd frame
        feature_extractor='InceptionV3'
    )

    # Process dataset
    csv_path = "/path/to/dataset/splits/dataset_splits.csv"
    output_dir = "/path/to/processed_data"

    stats = preprocessor.process_dataset(
        csv_path=csv_path,
        output_dir=output_dir,
        save_features=True,
        save_frames=False
    )

    print(f"Processing statistics: {stats}")
