
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, optimizers, callbacks
from tensorflow.keras.applications import InceptionV3
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import json
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from datetime import datetime
import os

class AnimalBehaviorClassifier:
    """
    Animal behavior classification model with multiple architecture options
    """

    def __init__(self, 
                 n_classes,
                 sequence_length=30,
                 feature_dim=2048,
                 model_type='lstm',
                 lstm_units=128,
                 dropout_rate=0.3,
                 learning_rate=0.001):
        """
        Initialize the classifier

        Args:
            n_classes (int): Number of behavior classes
            sequence_length (int): Length of video sequences
            feature_dim (int): Dimension of input features
            model_type (str): Type of model ('lstm', '3dcnn', 'cnn_lstm')
            lstm_units (int): Number of LSTM units
            dropout_rate (float): Dropout rate for regularization
            learning_rate (float): Learning rate for optimizer
        """

        self.n_classes = n_classes
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.model_type = model_type
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate

        self.model = None
        self.history = None

        print(f"Initializing {model_type} model for {n_classes} classes")

    def build_lstm_model(self):
        """Build LSTM-based model for sequence classification"""

        # Input layer for feature sequences
        inputs = layers.Input(shape=(self.sequence_length, self.feature_dim))

        # LSTM layers with dropout
        x = layers.LSTM(self.lstm_units, return_sequences=True, dropout=self.dropout_rate)(inputs)
        x = layers.LSTM(self.lstm_units // 2, dropout=self.dropout_rate)(x)

        # Dense layers
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(self.dropout_rate)(x)

        # Output layer
        outputs = layers.Dense(self.n_classes, activation='softmax')(x)

        model = Model(inputs, outputs, name='lstm_behavior_classifier')

        return model

    def build_3dcnn_model(self, input_shape=(30, 224, 224, 3)):
        """Build 3D CNN model for video classification"""

        inputs = layers.Input(shape=input_shape)

        # 3D Convolutional layers
        x = layers.Conv3D(64, (3, 3, 3), activation='relu', padding='same')(inputs)
        x = layers.MaxPooling3D((2, 2, 2), padding='same')(x)

        x = layers.Conv3D(128, (3, 3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling3D((2, 2, 2), padding='same')(x)

        x = layers.Conv3D(256, (3, 3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling3D((2, 2, 2), padding='same')(x)

        x = layers.Conv3D(512, (3, 3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling3D((2, 2, 2), padding='same')(x)

        # Global average pooling
        x = layers.GlobalAveragePooling3D()(x)

        # Dense layers
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(self.dropout_rate)(x)

        # Output layer
        outputs = layers.Dense(self.n_classes, activation='softmax')(x)

        model = Model(inputs, outputs, name='3dcnn_behavior_classifier')

        return model

    def build_cnn_lstm_model(self, frame_shape=(224, 224, 3)):
        """Build CNN+LSTM model that processes frame sequences"""

        # CNN feature extractor for individual frames
        frame_input = layers.Input(shape=frame_shape)

        # Use pre-trained CNN (InceptionV3) as feature extractor
        base_cnn = InceptionV3(
            weights='imagenet',
            include_top=False,
            pooling='avg',
            input_shape=frame_shape
        )

        # Freeze CNN weights
        base_cnn.trainable = False

        frame_features = base_cnn(frame_input)
        frame_features = layers.Dense(512, activation='relu')(frame_features)
        frame_features = layers.Dropout(self.dropout_rate)(frame_features)

        frame_model = Model(frame_input, frame_features)

        # Sequence input
        sequence_input = layers.Input(shape=(self.sequence_length, *frame_shape))

        # Apply CNN to each frame
        frame_features_seq = layers.TimeDistributed(frame_model)(sequence_input)

        # LSTM for temporal modeling
        x = layers.LSTM(self.lstm_units, return_sequences=True, dropout=self.dropout_rate)(frame_features_seq)
        x = layers.LSTM(self.lstm_units // 2, dropout=self.dropout_rate)(x)

        # Dense layers
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(self.dropout_rate)(x)

        # Output layer
        outputs = layers.Dense(self.n_classes, activation='softmax')(x)

        model = Model(sequence_input, outputs, name='cnn_lstm_behavior_classifier')

        return model

    def build_model(self, input_shape=None):
        """Build model based on specified type"""

        if self.model_type == 'lstm':
            self.model = self.build_lstm_model()
        elif self.model_type == '3dcnn':
            if input_shape is None:
                input_shape = (self.sequence_length, 224, 224, 3)
            self.model = self.build_3dcnn_model(input_shape)
        elif self.model_type == 'cnn_lstm':
            if input_shape is None:
                input_shape = (224, 224, 3)
            self.model = self.build_cnn_lstm_model(input_shape)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        # Compile model
        optimizer = optimizers.Adam(learning_rate=self.learning_rate)

        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )

        # Print model summary
        print(f"\nModel architecture ({self.model_type}):")
        self.model.summary()

        return self.model

    def train(self, 
              train_generator, 
              val_generator,
              train_steps,
              val_steps,
              epochs=50,
              callbacks_list=None,
              save_dir='./models'):
        """
        Train the model

        Args:
            train_generator: Training data generator
            val_generator: Validation data generator  
            train_steps (int): Steps per training epoch
            val_steps (int): Steps per validation epoch
            epochs (int): Number of training epochs
            callbacks_list (list): List of Keras callbacks
            save_dir (str): Directory to save model and results
        """

        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        # Create save directory
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Default callbacks
        if callbacks_list is None:
            callbacks_list = [
                callbacks.ModelCheckpoint(
                    filepath=save_path / f'best_{self.model_type}_model.h5',
                    monitor='val_accuracy',
                    save_best_only=True,
                    save_weights_only=False,
                    verbose=1
                ),
                callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=10,
                    min_lr=1e-7,
                    verbose=1
                ),
                callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=15,
                    restore_best_weights=True,
                    verbose=1
                )
            ]

        print(f"\nStarting training for {epochs} epochs...")

        # Train model
        self.history = self.model.fit(
            train_generator,
            steps_per_epoch=train_steps,
            epochs=epochs,
            validation_data=val_generator,
            validation_steps=val_steps,
            callbacks=callbacks_list,
            verbose=1
        )

        # Save final model
        final_model_path = save_path / f'final_{self.model_type}_model.h5'
        self.model.save(final_model_path)

        # Save training history
        history_path = save_path / f'training_history_{self.model_type}.json'
        with open(history_path, 'w') as f:
            json.dump(self.history.history, f, indent=2)

        print(f"\nTraining complete!")
        print(f"Best model saved to: {save_path / f'best_{self.model_type}_model.h5'}")
        print(f"Final model saved to: {final_model_path}")

        return self.history

    def evaluate(self, test_generator, test_steps, behavior_classes):
        """
        Evaluate model on test set

        Args:
            test_generator: Test data generator
            test_steps (int): Steps for test evaluation
            behavior_classes (list): List of behavior class names

        Returns:
            dict: Evaluation results
        """

        if self.model is None:
            raise ValueError("Model not built or loaded.")

        print("\nEvaluating model on test set...")

        # Evaluate model
        test_loss, test_accuracy, test_top_k = self.model.evaluate(
            test_generator,
            steps=test_steps,
            verbose=1
        )

        # Get predictions for detailed analysis
        predictions = self.model.predict(test_generator, steps=test_steps, verbose=1)

        # Get true labels
        test_generator_labels = []
        for _ in range(test_steps):
            _, labels = next(test_generator)
            test_generator_labels.extend(np.argmax(labels, axis=1))

        predicted_labels = np.argmax(predictions, axis=1)

        # Classification report
        report = classification_report(
            test_generator_labels[:len(predicted_labels)],
            predicted_labels,
            target_names=behavior_classes,
            output_dict=True
        )

        # Confusion matrix
        cm = confusion_matrix(
            test_generator_labels[:len(predicted_labels)],
            predicted_labels
        )

        results = {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_accuracy),
            'test_top_k_accuracy': float(test_top_k),
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'behavior_classes': behavior_classes
        }

        print(f"\nTest Results:")
        print(f"Accuracy: {test_accuracy:.4f}")
        print(f"Top-k Accuracy: {test_top_k:.4f}")
        print(f"Loss: {test_loss:.4f}")

        return results

    def plot_training_history(self, save_path=None):
        """Plot training history"""

        if self.history is None:
            print("No training history available.")
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Plot training & validation accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # Plot training & validation loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # Plot top-k accuracy
        if 'top_k_categorical_accuracy' in self.history.history:
            axes[1, 0].plot(self.history.history['top_k_categorical_accuracy'], label='Training Top-K')
            axes[1, 0].plot(self.history.history['val_top_k_categorical_accuracy'], label='Validation Top-K')
            axes[1, 0].set_title('Top-K Categorical Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-K Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True)

        # Plot learning rate if available
        if 'lr' in self.history.history:
            axes[1, 1].plot(self.history.history['lr'])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            print(f"Training history plot saved to: {save_path}")

        plt.show()

    def plot_confusion_matrix(self, confusion_matrix, behavior_classes, save_path=None):
        """Plot confusion matrix"""

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=behavior_classes,
            yticklabels=behavior_classes
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            print(f"Confusion matrix plot saved to: {save_path}")

        plt.show()

    def load_model(self, model_path):
        """Load pre-trained model"""

        self.model = keras.models.load_model(model_path)
        print(f"Model loaded from: {model_path}")

        return self.model

    def predict_video(self, video_features):
        """
        Predict behavior for a single video

        Args:
            video_features (numpy.ndarray): Features for video frames

        Returns:
            dict: Prediction results
        """

        if self.model is None:
            raise ValueError("Model not built or loaded.")

        # Ensure correct shape
        if len(video_features.shape) == 2:
            video_features = np.expand_dims(video_features, axis=0)

        # Make prediction
        prediction_probs = self.model.predict(video_features, verbose=0)
        predicted_class = np.argmax(prediction_probs, axis=1)[0]
        confidence = np.max(prediction_probs, axis=1)[0]

        return {
            'predicted_class': int(predicted_class),
            'confidence': float(confidence),
            'probabilities': prediction_probs[0].tolist()
        }


def train_behavior_classifier(processed_data_dir, 
                             model_type='lstm',
                             epochs=50,
                             batch_size=32,
                             learning_rate=0.001):
    """
    Complete training pipeline for animal behavior classifier

    Args:
        processed_data_dir (str): Directory containing processed video data
        model_type (str): Type of model to train
        epochs (int): Number of training epochs
        batch_size (int): Batch size for training
        learning_rate (float): Learning rate for optimizer
    """

    from video_preprocessing import create_data_generators

    # Load processed data
    processed_csv = Path(processed_data_dir) / 'processed_dataset.csv'
    features_dir = Path(processed_data_dir) / 'features'

    if not processed_csv.exists():
        raise FileNotFoundError(f"Processed dataset CSV not found: {processed_csv}")

    if not features_dir.exists():
        raise FileNotFoundError(f"Features directory not found: {features_dir}")

    # Load label encoder
    label_encoder_path = Path(processed_data_dir) / 'label_encoder.pkl'
    with open(label_encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)

    behavior_classes = label_encoder.classes_.tolist()
    n_classes = len(behavior_classes)

    print(f"Training {model_type} model for {n_classes} classes: {behavior_classes}")

    # Create data generators
    generators, steps, _ = create_data_generators(
        processed_csv_path=str(processed_csv),
        features_dir=str(features_dir),
        batch_size=batch_size,
        sequence_length=30,
        augment=True
    )

    # Initialize classifier
    classifier = AnimalBehaviorClassifier(
        n_classes=n_classes,
        sequence_length=30,
        feature_dim=2048,
        model_type=model_type,
        learning_rate=learning_rate
    )

    # Build model
    classifier.build_model()

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(processed_data_dir) / 'models' / f'{model_type}_{timestamp}'

    # Train model
    history = classifier.train(
        train_generator=generators['train'],
        val_generator=generators['val'],
        train_steps=steps['train_steps'],
        val_steps=steps['val_steps'],
        epochs=epochs,
        save_dir=str(output_dir)
    )

    # Evaluate on test set
    results = classifier.evaluate(
        test_generator=generators['test'],
        test_steps=steps['test_steps'],
        behavior_classes=behavior_classes
    )

    # Save evaluation results
    results_path = output_dir / 'evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Plot training history
    classifier.plot_training_history(
        save_path=output_dir / 'training_history.png'
    )

    # Plot confusion matrix
    classifier.plot_confusion_matrix(
        confusion_matrix=np.array(results['confusion_matrix']),
        behavior_classes=behavior_classes,
        save_path=output_dir / 'confusion_matrix.png'
    )

    print(f"\nTraining completed successfully!")
    print(f"Results saved to: {output_dir}")

    return classifier, results


# Example usage
if __name__ == "__main__":
    # Train different model types
    processed_data_dir = "/path/to/processed_data"

    # Train LSTM model
    lstm_classifier, lstm_results = train_behavior_classifier(
        processed_data_dir=processed_data_dir,
        model_type='lstm',
        epochs=50,
        batch_size=32,
        learning_rate=0.001
    )

    print(f"LSTM Model - Test Accuracy: {lstm_results['test_accuracy']:.4f}")
