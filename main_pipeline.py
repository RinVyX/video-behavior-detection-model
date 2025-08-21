
#!/usr/bin/env python3
"""
Animal Behavior Classification Pipeline
Complete workflow for training and deploying animal behavior classification models

Author: AI Expert Developer
Usage: python main_pipeline.py --help
"""

import argparse
import os
import sys
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
try:
    from dataset_split import create_dataset_splits, verify_split_integrity
    from video_preprocessing import VideoPreprocessor, create_data_generators
    from model_training import train_behavior_classifier, AnimalBehaviorClassifier
    from realtime_inference import RealTimeAnimalBehaviorDetector, run_realtime_detection
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure all pipeline scripts are in the same directory")
    sys.exit(1)

class AnimalBehaviorPipeline:
    """
    Complete pipeline for animal behavior classification
    """

    def __init__(self, dataset_root, output_dir=None):
        """
        Initialize the pipeline

        Args:
            dataset_root (str): Path to dataset root directory
            output_dir (str): Output directory for all results
        """

        self.dataset_root = Path(dataset_root)

        if output_dir is None:
            output_dir = self.dataset_root / 'pipeline_output'

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Pipeline directories
        self.splits_dir = self.dataset_root / 'splits'
        self.processed_dir = self.output_dir / 'processed_data'
        self.models_dir = self.output_dir / 'models'

        print(f"Pipeline initialized")
        print(f"Dataset root: {self.dataset_root}")
        print(f"Output directory: {self.output_dir}")

        # Check dataset structure
        self._validate_dataset_structure()

    def _validate_dataset_structure(self):
        """Validate that dataset has correct structure"""

        if not self.dataset_root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.dataset_root}")

        # Check for behavior folders
        behavior_folders = [f for f in self.dataset_root.iterdir() 
                           if f.is_dir() and f.name != 'splits' and not f.name.startswith('.')]

        if not behavior_folders:
            raise ValueError(f"No behavior folders found in {self.dataset_root}")

        print(f"Found {len(behavior_folders)} behavior classes:")
        for folder in behavior_folders:
            video_count = len([f for f in folder.iterdir() 
                             if f.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv', '.wmv'}])
            print(f"  - {folder.name}: {video_count} videos")

        if len(behavior_folders) < 2:
            print("Warning: Found less than 2 behavior classes. Consider adding more classes for better classification.")

    def step1_split_dataset(self, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_seed=42):
        """
        Step 1: Split dataset into train/validation/test sets

        Args:
            train_ratio (float): Proportion for training set
            val_ratio (float): Proportion for validation set
            test_ratio (float): Proportion for test set
            random_seed (int): Random seed for reproducibility

        Returns:
            dict: Split summary statistics
        """

        print("\n" + "="*60)
        print("STEP 1: SPLITTING DATASET")
        print("="*60)

        # Check if splits already exist
        if self.splits_dir.exists() and (self.splits_dir / 'dataset_splits.csv').exists():
            print("Dataset splits already exist. Verifying integrity...")
            if verify_split_integrity(str(self.dataset_root)):
                print("Existing splits are valid. Skipping split creation.")

                # Load existing split summary
                import pandas as pd
                df = pd.read_csv(self.splits_dir / 'dataset_splits.csv')

                summary = {}
                for behavior in df['behavior'].unique():
                    behavior_df = df[df['behavior'] == behavior]
                    summary[behavior] = {
                        'total': len(behavior_df),
                        'train': len(behavior_df[behavior_df['split'] == 'train']),
                        'val': len(behavior_df[behavior_df['split'] == 'val']),
                        'test': len(behavior_df[behavior_df['split'] == 'test'])
                    }

                return summary

        # Create new splits
        summary = create_dataset_splits(
            dataset_root=str(self.dataset_root),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed
        )

        print("\nDataset splitting completed successfully!")
        return summary

    def step2_preprocess_videos(self, 
                               target_size=(224, 224),
                               max_frames=30,
                               frame_step=2,
                               feature_extractor='InceptionV3'):
        """
        Step 2: Preprocess videos and extract features

        Args:
            target_size (tuple): Target frame size
            max_frames (int): Maximum frames per video
            frame_step (int): Frame sampling step
            feature_extractor (str): Feature extraction model

        Returns:
            dict: Processing statistics
        """

        print("\n" + "="*60)
        print("STEP 2: PREPROCESSING VIDEOS")
        print("="*60)

        # Check if preprocessing already done
        if (self.processed_dir.exists() and 
            (self.processed_dir / 'processed_dataset.csv').exists() and
            (self.processed_dir / 'features').exists()):

            print("Video preprocessing already completed. Skipping...")

            # Load existing processing stats
            results_file = self.processed_dir / 'processing_results.json'
            if results_file.exists():
                with open(results_file, 'r') as f:
                    return json.load(f)

        # Initialize preprocessor
        preprocessor = VideoPreprocessor(
            target_size=target_size,
            max_frames=max_frames,
            frame_step=frame_step,
            feature_extractor=feature_extractor
        )

        # Check if splits exist
        csv_path = self.splits_dir / 'dataset_splits.csv'
        if not csv_path.exists():
            raise FileNotFoundError("Dataset splits not found. Run step1_split_dataset first.")

        # Process dataset
        stats = preprocessor.process_dataset(
            csv_path=str(csv_path),
            output_dir=str(self.processed_dir),
            save_features=True,
            save_frames=False  # Save disk space
        )

        print("\nVideo preprocessing completed successfully!")
        return stats

    def step3_train_models(self, 
                          model_types=['lstm'],
                          epochs=50,
                          batch_size=32,
                          learning_rate=0.001):
        """
        Step 3: Train behavior classification models

        Args:
            model_types (list): List of model types to train
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            learning_rate (float): Learning rate

        Returns:
            dict: Training results for each model type
        """

        print("\n" + "="*60)
        print("STEP 3: TRAINING MODELS")
        print("="*60)

        # Check if preprocessing completed
        if not (self.processed_dir / 'processed_dataset.csv').exists():
            raise FileNotFoundError("Preprocessed data not found. Run step2_preprocess_videos first.")

        results = {}

        for model_type in model_types:
            print(f"\nTraining {model_type.upper()} model...")

            try:
                classifier, eval_results = train_behavior_classifier(
                    processed_data_dir=str(self.processed_dir),
                    model_type=model_type,
                    epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate
                )

                results[model_type] = {
                    'test_accuracy': eval_results['test_accuracy'],
                    'test_loss': eval_results['test_loss'],
                    'model_saved': True
                }

                print(f"{model_type.upper()} model training completed!")
                print(f"Test accuracy: {eval_results['test_accuracy']:.4f}")

            except Exception as e:
                print(f"Error training {model_type} model: {e}")
                results[model_type] = {
                    'error': str(e),
                    'model_saved': False
                }

        # Save training summary
        summary_file = self.output_dir / 'training_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(results, f, indent=2)

        print("\nModel training completed!")
        return results

    def step4_evaluate_models(self):
        """
        Step 4: Evaluate and compare trained models

        Returns:
            dict: Evaluation comparison
        """

        print("\n" + "="*60)
        print("STEP 4: MODEL EVALUATION")
        print("="*60)

        models_dir = self.processed_dir / 'models'

        if not models_dir.exists():
            raise FileNotFoundError("No trained models found. Run step3_train_models first.")

        # Find all trained models
        model_dirs = [d for d in models_dir.iterdir() if d.is_dir()]

        if not model_dirs:
            raise FileNotFoundError("No model directories found.")

        evaluation_results = {}

        for model_dir in model_dirs:
            model_name = model_dir.name
            eval_file = model_dir / 'evaluation_results.json'

            if eval_file.exists():
                with open(eval_file, 'r') as f:
                    eval_data = json.load(f)

                evaluation_results[model_name] = {
                    'test_accuracy': eval_data.get('test_accuracy', 0),
                    'test_loss': eval_data.get('test_loss', float('inf'))
                }

        if evaluation_results:
            # Find best model
            best_model = max(evaluation_results.keys(), 
                           key=lambda x: evaluation_results[x]['test_accuracy'])

            print("\nModel Evaluation Results:")
            print("-" * 40)

            for model_name, metrics in evaluation_results.items():
                status = " (BEST)" if model_name == best_model else ""
                print(f"{model_name}{status}:")
                print(f"  Accuracy: {metrics['test_accuracy']:.4f}")
                print(f"  Loss: {metrics['test_loss']:.4f}")

            # Save evaluation summary
            summary = {
                'model_comparison': evaluation_results,
                'best_model': best_model,
                'best_accuracy': evaluation_results[best_model]['test_accuracy']
            }

            eval_summary_file = self.output_dir / 'evaluation_summary.json'
            with open(eval_summary_file, 'w') as f:
                json.dump(summary, f, indent=2)

            return summary

        else:
            print("No evaluation results found.")
            return {}

    def step5_deploy_realtime(self, 
                             model_type='lstm',
                             video_source=0,
                             confidence_threshold=0.6):
        """
        Step 5: Deploy model for real-time inference

        Args:
            model_type (str): Type of model to deploy
            video_source: Video source for real-time detection
            confidence_threshold (float): Confidence threshold
        """

        print("\n" + "="*60)
        print("STEP 5: REAL-TIME DEPLOYMENT")
        print("="*60)

        # Find the best model of specified type
        models_dir = self.processed_dir / 'models'
        model_dirs = [d for d in models_dir.iterdir() 
                     if d.is_dir() and model_type in d.name.lower()]

        if not model_dirs:
            raise FileNotFoundError(f"No {model_type} models found.")

        # Use the most recent model
        latest_model_dir = max(model_dirs, key=lambda x: x.stat().st_mtime)

        model_path = latest_model_dir / f'best_{model_type}_model.h5'
        if not model_path.exists():
            model_path = latest_model_dir / f'final_{model_type}_model.h5'

        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found in {latest_model_dir}")

        label_encoder_path = self.processed_dir / 'label_encoder.pkl'

        if not label_encoder_path.exists():
            raise FileNotFoundError("Label encoder not found.")

        print(f"Deploying model: {model_path.name}")
        print(f"From directory: {latest_model_dir.name}")
        print(f"Video source: {video_source}")
        print(f"Confidence threshold: {confidence_threshold}")
        print("\nPress 'q' in the video window to stop detection.")

        # Run real-time detection
        run_realtime_detection(
            model_path=str(model_path),
            label_encoder_path=str(label_encoder_path),
            video_source=video_source,
            confidence_threshold=confidence_threshold
        )

    def run_full_pipeline(self, 
                         train_ratio=0.7,
                         val_ratio=0.15,
                         test_ratio=0.15,
                         target_size=(224, 224),
                         max_frames=30,
                         model_types=['lstm'],
                         epochs=50,
                         batch_size=32):
        """
        Run the complete pipeline from start to finish

        Args:
            train_ratio (float): Training set ratio
            val_ratio (float): Validation set ratio
            test_ratio (float): Test set ratio
            target_size (tuple): Frame target size
            max_frames (int): Maximum frames per video
            model_types (list): Model types to train
            epochs (int): Training epochs
            batch_size (int): Batch size

        Returns:
            dict: Complete pipeline results
        """

        print("\n" + "="*80)
        print("ANIMAL BEHAVIOR CLASSIFICATION - FULL PIPELINE")
        print("="*80)

        results = {}

        try:
            # Step 1: Split dataset
            split_summary = self.step1_split_dataset(
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio
            )
            results['split_summary'] = split_summary

            # Step 2: Preprocess videos
            preprocess_stats = self.step2_preprocess_videos(
                target_size=target_size,
                max_frames=max_frames
            )
            results['preprocess_stats'] = preprocess_stats

            # Step 3: Train models
            training_results = self.step3_train_models(
                model_types=model_types,
                epochs=epochs,
                batch_size=batch_size
            )
            results['training_results'] = training_results

            # Step 4: Evaluate models
            evaluation_summary = self.step4_evaluate_models()
            results['evaluation_summary'] = evaluation_summary

            # Save complete results
            pipeline_results_file = self.output_dir / 'pipeline_results.json'
            with open(pipeline_results_file, 'w') as f:
                json.dump(results, f, indent=2)

            print("\n" + "="*80)
            print("PIPELINE COMPLETED SUCCESSFULLY!")
            print("="*80)

            if evaluation_summary:
                best_model = evaluation_summary.get('best_model', 'Unknown')
                best_accuracy = evaluation_summary.get('best_accuracy', 0)
                print(f"Best model: {best_model}")
                print(f"Best accuracy: {best_accuracy:.4f}")

            print(f"\nAll results saved to: {self.output_dir}")
            print("\nTo run real-time detection:")
            print(f"python main_pipeline.py deploy --dataset_root {self.dataset_root} --output_dir {self.output_dir}")

            return results

        except Exception as e:
            print(f"\nPipeline failed at step: {e}")
            results['error'] = str(e)
            return results


def main():
    """Main function with command line interface"""

    parser = argparse.ArgumentParser(description='Animal Behavior Classification Pipeline')

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Full pipeline command
    full_parser = subparsers.add_parser('full', help='Run complete pipeline')
    full_parser.add_argument('--dataset_root', required=True, help='Path to dataset root directory')
    full_parser.add_argument('--output_dir', help='Output directory for results')
    full_parser.add_argument('--train_ratio', type=float, default=0.7, help='Training set ratio')
    full_parser.add_argument('--val_ratio', type=float, default=0.15, help='Validation set ratio')
    full_parser.add_argument('--test_ratio', type=float, default=0.15, help='Test set ratio')
    full_parser.add_argument('--max_frames', type=int, default=30, help='Maximum frames per video')
    full_parser.add_argument('--epochs', type=int, default=50, help='Training epochs')
    full_parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    full_parser.add_argument('--model_types', nargs='+', default=['lstm'], 
                           choices=['lstm', '3dcnn', 'cnn_lstm'], help='Model types to train')

    # Individual step commands
    split_parser = subparsers.add_parser('split', help='Split dataset only')
    split_parser.add_argument('--dataset_root', required=True, help='Path to dataset root directory')
    split_parser.add_argument('--train_ratio', type=float, default=0.7, help='Training set ratio')
    split_parser.add_argument('--val_ratio', type=float, default=0.15, help='Validation set ratio')
    split_parser.add_argument('--test_ratio', type=float, default=0.15, help='Test set ratio')

    preprocess_parser = subparsers.add_parser('preprocess', help='Preprocess videos only')
    preprocess_parser.add_argument('--dataset_root', required=True, help='Path to dataset root directory')
    preprocess_parser.add_argument('--output_dir', help='Output directory for results')
    preprocess_parser.add_argument('--max_frames', type=int, default=30, help='Maximum frames per video')

    train_parser = subparsers.add_parser('train', help='Train models only')
    train_parser.add_argument('--dataset_root', required=True, help='Path to dataset root directory')
    train_parser.add_argument('--output_dir', help='Output directory for results')
    train_parser.add_argument('--epochs', type=int, default=50, help='Training epochs')
    train_parser.add_argument('--model_types', nargs='+', default=['lstm'], 
                            choices=['lstm', '3dcnn', 'cnn_lstm'], help='Model types to train')

    deploy_parser = subparsers.add_parser('deploy', help='Deploy for real-time detection')
    deploy_parser.add_argument('--dataset_root', required=True, help='Path to dataset root directory')
    deploy_parser.add_argument('--output_dir', help='Output directory for results')
    deploy_parser.add_argument('--model_type', default='lstm', choices=['lstm', '3dcnn', 'cnn_lstm'],
                             help='Model type to deploy')
    deploy_parser.add_argument('--video_source', default=0, help='Video source (0 for webcam or path to video file)')
    deploy_parser.add_argument('--confidence_threshold', type=float, default=0.6, help='Confidence threshold')

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    # Initialize pipeline
    pipeline = AnimalBehaviorPipeline(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir
    )

    # Execute command
    if args.command == 'full':
        pipeline.run_full_pipeline(
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            max_frames=args.max_frames,
            model_types=args.model_types,
            epochs=args.epochs,
            batch_size=args.batch_size
        )

    elif args.command == 'split':
        pipeline.step1_split_dataset(
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio
        )

    elif args.command == 'preprocess':
        pipeline.step2_preprocess_videos(
            max_frames=args.max_frames
        )

    elif args.command == 'train':
        pipeline.step3_train_models(
            model_types=args.model_types,
            epochs=args.epochs
        )

    elif args.command == 'deploy':
        # Try to convert video_source to int (for webcam), keep as string if not possible
        try:
            video_source = int(args.video_source)
        except ValueError:
            video_source = args.video_source

        pipeline.step5_deploy_realtime(
            model_type=args.model_type,
            video_source=video_source,
            confidence_threshold=args.confidence_threshold
        )


if __name__ == "__main__":
    main()
