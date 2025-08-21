
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
from pathlib import Path
import time
from collections import deque
import threading
import queue
import json
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import warnings
warnings.filterwarnings('ignore')

class RealTimeAnimalBehaviorDetector:
    """
    Real-time animal behavior detection from live video stream
    """

    def __init__(self, 
                 model_path,
                 label_encoder_path,
                 config_path=None,
                 target_size=(224, 224),
                 sequence_length=30,
                 frame_buffer_size=100,
                 confidence_threshold=0.5,
                 smoothing_window=5):
        """
        Initialize real-time behavior detector

        Args:
            model_path (str): Path to trained model
            label_encoder_path (str): Path to label encoder
            config_path (str): Path to model configuration
            target_size (tuple): Target frame size for processing
            sequence_length (int): Number of frames for prediction
            frame_buffer_size (int): Size of frame buffer
            confidence_threshold (float): Minimum confidence for predictions
            smoothing_window (int): Window size for prediction smoothing
        """

        self.model_path = model_path
        self.label_encoder_path = label_encoder_path
        self.target_size = target_size
        self.sequence_length = sequence_length
        self.frame_buffer_size = frame_buffer_size
        self.confidence_threshold = confidence_threshold
        self.smoothing_window = smoothing_window

        # Load model and label encoder
        self._load_model_and_encoder()

        # Initialize buffers and queues
        self.frame_buffer = deque(maxlen=frame_buffer_size)
        self.feature_buffer = deque(maxlen=sequence_length)
        self.prediction_buffer = deque(maxlen=smoothing_window)

        # Threading components
        self.frame_queue = queue.Queue(maxsize=10)
        self.feature_queue = queue.Queue(maxsize=10)
        self.prediction_queue = queue.Queue(maxsize=10)

        # Control flags
        self.running = False
        self.processing = False

        # Statistics
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        self.prediction_history = []

        print(f"Real-time detector initialized")
        print(f"Model: {Path(model_path).name}")
        print(f"Classes: {self.behavior_classes}")
        print(f"Sequence length: {sequence_length}")

    def _load_model_and_encoder(self):
        """Load trained model and label encoder"""

        # Load model
        print(f"Loading model from: {self.model_path}")
        self.model = keras.models.load_model(self.model_path)

        # Load label encoder
        print(f"Loading label encoder from: {self.label_encoder_path}")
        with open(self.label_encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)

        self.behavior_classes = self.label_encoder.classes_.tolist()
        self.n_classes = len(self.behavior_classes)

        # Setup feature extractor (same as used in training)
        from tensorflow.keras.applications import InceptionV3
        from tensorflow.keras.applications.inception_v3 import preprocess_input

        self.feature_extractor = InceptionV3(
            weights='imagenet',
            include_top=False,
            pooling='avg',
            input_shape=(*self.target_size, 3)
        )

        self.preprocess_input = preprocess_input

    def preprocess_frame(self, frame):
        """
        Preprocess single frame for feature extraction

        Args:
            frame (numpy.ndarray): Input frame

        Returns:
            numpy.ndarray: Preprocessed frame
        """

        # Resize frame
        frame_resized = cv2.resize(frame, self.target_size)

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

        # Normalize to [0, 1]
        frame_normalized = frame_rgb.astype(np.float32) / 255.0

        return frame_normalized

    def extract_features(self, frame):
        """
        Extract features from preprocessed frame

        Args:
            frame (numpy.ndarray): Preprocessed frame

        Returns:
            numpy.ndarray: Feature vector
        """

        # Prepare for InceptionV3
        frame_batch = np.expand_dims(frame * 255.0, axis=0)
        frame_preprocessed = self.preprocess_input(frame_batch)

        # Extract features
        features = self.feature_extractor.predict(frame_preprocessed, verbose=0)

        return features[0]  # Remove batch dimension

    def make_prediction(self, feature_sequence):
        """
        Make behavior prediction from feature sequence

        Args:
            feature_sequence (numpy.ndarray): Sequence of features

        Returns:
            dict: Prediction results
        """

        if len(feature_sequence) < self.sequence_length:
            return None

        # Prepare sequence for model
        sequence_array = np.array(list(feature_sequence))
        sequence_batch = np.expand_dims(sequence_array, axis=0)

        # Make prediction
        prediction_probs = self.model.predict(sequence_batch, verbose=0)

        predicted_class_idx = np.argmax(prediction_probs[0])
        confidence = np.max(prediction_probs[0])
        predicted_class = self.behavior_classes[predicted_class_idx]

        # Get top 3 predictions
        top_indices = np.argsort(prediction_probs[0])[::-1][:3]
        top_predictions = [
            {
                'class': self.behavior_classes[idx],
                'confidence': float(prediction_probs[0][idx])
            }
            for idx in top_indices
        ]

        return {
            'predicted_class': predicted_class,
            'predicted_class_idx': int(predicted_class_idx),
            'confidence': float(confidence),
            'top_predictions': top_predictions,
            'all_probabilities': prediction_probs[0].tolist(),
            'timestamp': time.time()
        }

    def smooth_predictions(self, prediction):
        """Apply temporal smoothing to predictions"""

        if prediction is None:
            return None

        # Add to buffer
        self.prediction_buffer.append(prediction)

        if len(self.prediction_buffer) < self.smoothing_window:
            return prediction

        # Calculate average confidence for each class
        class_confidences = np.zeros(self.n_classes)

        for pred in self.prediction_buffer:
            class_confidences[pred['predicted_class_idx']] += pred['confidence']

        # Find most confident class over smoothing window
        smoothed_class_idx = np.argmax(class_confidences)
        smoothed_confidence = class_confidences[smoothed_class_idx] / len(self.prediction_buffer)

        smoothed_prediction = {
            'predicted_class': self.behavior_classes[smoothed_class_idx],
            'predicted_class_idx': int(smoothed_class_idx),
            'confidence': float(smoothed_confidence),
            'smoothed': True,
            'timestamp': time.time()
        }

        return smoothed_prediction

    def frame_capture_thread(self, video_source=0):
        """Thread for capturing frames from video source"""

        cap = cv2.VideoCapture(video_source)

        if not cap.isOpened():
            raise ValueError(f"Could not open video source: {video_source}")

        # Set camera properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        print(f"Video capture started from source: {video_source}")

        while self.running:
            ret, frame = cap.read()

            if not ret:
                print("Failed to capture frame")
                continue

            # Add frame to buffer
            self.frame_buffer.append(frame.copy())

            # Send frame for processing (non-blocking)
            try:
                self.frame_queue.put(frame, timeout=0.001)
            except queue.Full:
                pass  # Skip frame if queue is full

            # Update FPS counter
            self.fps_counter += 1
            current_time = time.time()
            if current_time - self.fps_start_time >= 1.0:
                self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
                self.fps_counter = 0
                self.fps_start_time = current_time

        cap.release()
        print("Frame capture stopped")

    def feature_extraction_thread(self):
        """Thread for extracting features from frames"""

        print("Feature extraction thread started")

        while self.running:
            try:
                frame = self.frame_queue.get(timeout=1.0)

                # Preprocess frame
                processed_frame = self.preprocess_frame(frame)

                # Extract features
                features = self.extract_features(processed_frame)

                # Add to feature buffer
                self.feature_buffer.append(features)

                # Send features for prediction (non-blocking)
                try:
                    if len(self.feature_buffer) >= self.sequence_length:
                        self.feature_queue.put(list(self.feature_buffer), timeout=0.001)
                except queue.Full:
                    pass  # Skip if queue is full

                self.frame_queue.task_done()

            except queue.Empty:
                continue

        print("Feature extraction thread stopped")

    def prediction_thread(self):
        """Thread for making behavior predictions"""

        print("Prediction thread started")

        while self.running:
            try:
                feature_sequence = self.feature_queue.get(timeout=1.0)

                # Make prediction
                prediction = self.make_prediction(feature_sequence)

                if prediction is not None:
                    # Apply smoothing
                    smoothed_prediction = self.smooth_predictions(prediction)

                    # Store prediction history
                    self.prediction_history.append(smoothed_prediction)

                    # Send prediction for display (non-blocking)
                    try:
                        self.prediction_queue.put(smoothed_prediction, timeout=0.001)
                    except queue.Full:
                        pass  # Skip if queue is full

                self.feature_queue.task_done()

            except queue.Empty:
                continue

        print("Prediction thread stopped")

    def run_detection(self, video_source=0, display=True, save_results=False, output_dir=None):
        """
        Run real-time behavior detection

        Args:
            video_source: Video source (0 for webcam, or path to video file)
            display (bool): Whether to display real-time results
            save_results (bool): Whether to save detection results
            output_dir (str): Directory to save results
        """

        self.running = True
        self.processing = True

        print(f"Starting real-time detection...")
        print(f"Video source: {video_source}")
        print(f"Press 'q' to quit")

        # Start processing threads
        capture_thread = threading.Thread(target=self.frame_capture_thread, args=(video_source,))
        feature_thread = threading.Thread(target=self.feature_extraction_thread)
        prediction_thread = threading.Thread(target=self.prediction_thread)

        capture_thread.start()
        feature_thread.start()
        prediction_thread.start()

        # Main display loop
        current_prediction = None

        try:
            while self.processing:
                # Get latest prediction
                try:
                    current_prediction = self.prediction_queue.get_nowait()
                except queue.Empty:
                    pass

                if display and len(self.frame_buffer) > 0:
                    # Get latest frame
                    display_frame = self.frame_buffer[-1].copy()

                    # Add prediction overlay
                    self._add_prediction_overlay(display_frame, current_prediction)

                    # Display frame
                    cv2.imshow('Animal Behavior Detection', display_frame)

                    # Check for quit key
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break

                time.sleep(0.01)  # Small delay to prevent high CPU usage

        except KeyboardInterrupt:
            print("\nStopping detection...")

        # Stop threads
        self.running = False
        self.processing = False

        # Wait for threads to finish
        capture_thread.join()
        feature_thread.join() 
        prediction_thread.join()

        if display:
            cv2.destroyAllWindows()

        # Save results if requested
        if save_results and self.prediction_history:
            self._save_results(output_dir)

        print("Detection stopped")

    def _add_prediction_overlay(self, frame, prediction):
        """Add prediction information overlay to frame"""

        height, width = frame.shape[:2]

        # Add semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Add FPS
        cv2.putText(frame, f"FPS: {self.current_fps:.1f}", 
                   (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Add buffer status
        buffer_status = f"Buffer: {len(self.feature_buffer)}/{self.sequence_length}"
        cv2.putText(frame, buffer_status, 
                   (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Add prediction if available
        if prediction is not None:
            predicted_class = prediction['predicted_class']
            confidence = prediction['confidence']

            # Choose color based on confidence
            if confidence >= self.confidence_threshold:
                color = (0, 255, 0)  # Green for high confidence
            else:
                color = (0, 255, 255)  # Yellow for low confidence

            # Add prediction text
            pred_text = f"Behavior: {predicted_class}"
            conf_text = f"Confidence: {confidence:.2f}"

            cv2.putText(frame, pred_text, 
                       (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, conf_text, 
                       (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Add confidence bar
            bar_width = int(300 * confidence)
            cv2.rectangle(frame, (420, 85), (420 + bar_width, 105), color, -1)
            cv2.rectangle(frame, (420, 85), (720, 105), (255, 255, 255), 2)
        else:
            cv2.putText(frame, "Analyzing...", 
                       (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    def _save_results(self, output_dir):
        """Save detection results to file"""

        if output_dir is None:
            output_dir = f"./detection_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save prediction history
        results_file = output_path / 'detection_results.json'
        with open(results_file, 'w') as f:
            json.dump(self.prediction_history, f, indent=2)

        print(f"Results saved to: {results_file}")

        # Create and save summary statistics
        self._create_summary_report(output_path)

    def _create_summary_report(self, output_path):
        """Create summary report of detection session"""

        if not self.prediction_history:
            return

        # Calculate statistics
        total_predictions = len(self.prediction_history)
        class_counts = {}
        high_conf_counts = {}

        for pred in self.prediction_history:
            class_name = pred['predicted_class']
            confidence = pred['confidence']

            class_counts[class_name] = class_counts.get(class_name, 0) + 1

            if confidence >= self.confidence_threshold:
                high_conf_counts[class_name] = high_conf_counts.get(class_name, 0) + 1

        # Create summary
        summary = {
            'session_info': {
                'total_predictions': total_predictions,
                'confidence_threshold': self.confidence_threshold,
                'sequence_length': self.sequence_length,
                'smoothing_window': self.smoothing_window
            },
            'class_distribution': class_counts,
            'high_confidence_predictions': high_conf_counts,
            'behavior_classes': self.behavior_classes
        }

        # Save summary
        summary_file = output_path / 'session_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"Summary report saved to: {summary_file}")


def run_realtime_detection(model_path, 
                          label_encoder_path, 
                          video_source=0,
                          confidence_threshold=0.5):
    """
    Convenience function to run real-time detection

    Args:
        model_path (str): Path to trained model
        label_encoder_path (str): Path to label encoder
        video_source: Video source (0 for webcam, or path to video file)
        confidence_threshold (float): Minimum confidence for predictions
    """

    # Initialize detector
    detector = RealTimeAnimalBehaviorDetector(
        model_path=model_path,
        label_encoder_path=label_encoder_path,
        confidence_threshold=confidence_threshold
    )

    # Run detection
    detector.run_detection(
        video_source=video_source,
        display=True,
        save_results=True
    )


# Example usage
if __name__ == "__main__":
    # Paths to trained model and label encoder
    model_path = "/path/to/trained/model/best_lstm_model.h5"
    label_encoder_path = "/path/to/processed_data/label_encoder.pkl"

    # Run real-time detection
    run_realtime_detection(
        model_path=model_path,
        label_encoder_path=label_encoder_path,
        video_source=0,  # Use webcam
        confidence_threshold=0.6
    )
