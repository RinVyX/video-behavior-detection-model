# Animal Behavior Classification Pipeline

A complete deep learning pipeline for automatic animal behavior classification from video data. This system uses state-of-the-art computer vision and machine learning techniques to analyze animal videos and classify behaviors in real-time.

## Features

- **Automatic Dataset Splitting**: Intelligently splits your video dataset into train/validation/test sets
- **Video Preprocessing**: Extracts frames and features from videos using pre-trained CNNs
- **Multiple Model Architectures**: Supports LSTM, 3D CNN, and CNN+LSTM hybrid models
- **Real-time Inference**: Live video analysis with behavior detection and confidence scoring
- **Comprehensive Evaluation**: Detailed performance metrics and visualization
- **Easy-to-use Pipeline**: Single command execution for the entire workflow

## System Requirements

- Python 3.7 or higher
- GPU recommended for training (but CPU works too)
- Minimum 8GB RAM (16GB+ recommended)
- Sufficient storage space for video datasets

## Installation

1. Clone or download all pipeline scripts to a directory
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

3. For GPU support (recommended), install CUDA-compatible TensorFlow:

```bash
pip install tensorflow-gpu>=2.8.0
```

## Dataset Structure

Organize your animal behavior videos in the following structure:

```
dataset_root/
├── behavior1/          # e.g., "eating"
│   ├── video1.mp4
│   ├── video2.avi
│   └── ...
├── behavior2/          # e.g., "sleeping"
│   ├── video1.mp4
│   └── ...
├── behavior3/          # e.g., "playing"
│   ├── video1.mp4
│   └── ...
└── ...
```

### Supported Video Formats
- MP4 (.mp4)
- AVI (.avi)
- MOV (.mov)
- MKV (.mkv)
- WMV (.wmv)
- FLV (.flv)
- WebM (.webm)

## Quick Start

### Option 1: Run Complete Pipeline

```bash
python main_pipeline.py full --dataset_root /path/to/your/dataset --epochs 50
```

### Option 2: Step-by-Step Execution

1. **Split Dataset**:
```bash
python main_pipeline.py split --dataset_root /path/to/your/dataset
```

2. **Preprocess Videos**:
```bash
python main_pipeline.py preprocess --dataset_root /path/to/your/dataset
```

3. **Train Models**:
```bash
python main_pipeline.py train --dataset_root /path/to/your/dataset --model_types lstm 3dcnn
```

4. **Deploy for Real-time Detection**:
```bash
python main_pipeline.py deploy --dataset_root /path/to/your/dataset --video_source 0
```

## Individual Script Usage

### 1. Dataset Splitting (`dataset_split.py`)

```python
from dataset_split import create_dataset_splits

summary = create_dataset_splits(
    dataset_root="/path/to/dataset",
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    random_seed=42
)
```

### 2. Video Preprocessing (`video_preprocessing.py`)

```python
from video_preprocessing import VideoPreprocessor

preprocessor = VideoPreprocessor(
    target_size=(224, 224),
    max_frames=30,
    frame_step=2
)

stats = preprocessor.process_dataset(
    csv_path="/path/to/dataset_splits.csv",
    output_dir="/path/to/output"
)
```

### 3. Model Training (`model_training.py`)

```python
from model_training import train_behavior_classifier

classifier, results = train_behavior_classifier(
    processed_data_dir="/path/to/processed_data",
    model_type='lstm',
    epochs=50
)
```

### 4. Real-time Inference (`realtime_inference.py`)

```python
from realtime_inference import run_realtime_detection

run_realtime_detection(
    model_path="/path/to/model.h5",
    label_encoder_path="/path/to/label_encoder.pkl",
    video_source=0  # 0 for webcam, or path to video file
)
```

## Model Architectures

### 1. LSTM Model (Recommended)
- Uses pre-trained CNN features as input
- LSTM layers for temporal modeling
- Best balance of performance and training time
- Memory efficient

### 2. 3D CNN Model
- Processes raw video frames directly
- 3D convolutional layers capture spatiotemporal features
- Higher accuracy potential but more resource intensive
- Requires more training data

### 3. CNN+LSTM Hybrid
- Combines CNN feature extraction with LSTM temporal modeling
- Frame-by-frame CNN processing followed by LSTM
- Good for complex behaviors
- Longer training time

## Configuration Options

### Training Parameters
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size for training (default: 32)
- `--learning_rate`: Learning rate (default: 0.001)
- `--model_types`: Models to train (choices: lstm, 3dcnn, cnn_lstm)

### Video Processing Parameters
- `--max_frames`: Maximum frames per video (default: 30)
- `--target_size`: Frame resize dimensions (default: 224x224)
- `--frame_step`: Frame sampling step (default: 2)

### Real-time Detection Parameters
- `--confidence_threshold`: Minimum confidence for predictions (default: 0.6)
- `--video_source`: Video input (0 for webcam, or file path)

## Output Structure

After running the pipeline, you'll get:

```
output_directory/
├── processed_data/
│   ├── features/              # Extracted CNN features
│   ├── processed_dataset.csv  # Dataset metadata
│   ├── label_encoder.pkl      # Class label encoder
│   └── processing_results.json
├── models/
│   ├── lstm_YYYYMMDD_HHMMSS/
│   │   ├── best_lstm_model.h5
│   │   ├── training_history.png
│   │   ├── confusion_matrix.png
│   │   └── evaluation_results.json
│   └── ...
└── pipeline_results.json     # Complete pipeline summary
```

## Performance Tips

### For Better Accuracy:
1. Use more training data (100+ videos per behavior)
2. Ensure videos are high quality and well-lit
3. Use consistent video lengths and frame rates
4. Increase training epochs for complex behaviors
5. Try different model architectures

### For Faster Training:
1. Use GPU acceleration
2. Reduce max_frames parameter
3. Increase frame_step (sample fewer frames)
4. Use smaller batch_size if memory limited
5. Start with LSTM model (fastest to train)

### For Real-time Performance:
1. Use smaller input frame size
2. Reduce sequence_length for faster response
3. Use model optimization techniques
4. Consider edge deployment optimizations

## Troubleshooting

### Common Issues:

1. **Out of Memory Error**:
   - Reduce batch_size
   - Reduce max_frames
   - Use smaller target_size

2. **Slow Training**:
   - Enable GPU acceleration
   - Reduce dataset size for testing
   - Use smaller model architecture

3. **Poor Accuracy**:
   - Increase training data
   - Check data quality and labeling
   - Try different model architectures
   - Increase training epochs

4. **Real-time Detection Issues**:
   - Check camera permissions
   - Verify model and label encoder paths
   - Adjust confidence threshold

### Error Messages:

- `FileNotFoundError`: Check file paths and dataset structure
- `CUDA errors`: Install proper GPU drivers and CUDA toolkit
- `Import errors`: Install all required dependencies

## Advanced Usage

### Custom Model Architecture

```python
from model_training import AnimalBehaviorClassifier

classifier = AnimalBehaviorClassifier(
    n_classes=5,
    sequence_length=30,
    lstm_units=256,
    dropout_rate=0.4
)

model = classifier.build_model()
```

### Batch Prediction

```python
from realtime_inference import RealTimeAnimalBehaviorDetector

detector = RealTimeAnimalBehaviorDetector(
    model_path="model.h5",
    label_encoder_path="encoder.pkl"
)

# Process multiple videos
for video_path in video_list:
    frames = detector.extract_frames(video_path)
    features = detector.extract_features_from_frames(frames)
    prediction = detector.make_prediction(features)
```

## License

This project is released under the MIT License. Feel free to use, modify, and distribute as needed.

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## Citation

If you use this pipeline in your research, please cite:

```
Animal Behavior Classification Pipeline
AI Expert Developer, 2024
GitHub: [Your Repository URL]
```

## Support

For questions and support:
1. Check the troubleshooting section above
2. Review the example usage in each script
3. Ensure all dependencies are properly installed
4. Verify your dataset structure matches the requirements

## Changelog

### Version 1.0.0
- Initial release with complete pipeline
- Support for LSTM, 3D CNN, and hybrid models
- Real-time inference capabilities
- Comprehensive evaluation and visualization

---

**Happy Animal Behavior Classification!** 🐾
