import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification
import datetime
import os

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

print(f"TensorFlow version: {tf.__version__}")

# =============================================================================
# CUSTOM CALLBACK FOR DETAILED TENSORBOARD LOGGING
# =============================================================================

class DetailedTensorBoardCallback(tf.keras.callbacks.Callback):
    """Custom callback to log detailed metrics to TensorBoard"""
    
    def __init__(self, log_dir, validation_data):
        super().__init__()
        self.log_dir = log_dir
        self.validation_data = validation_data
        self.writer = tf.summary.create_file_writer(log_dir)
        
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        
        # Log all training metrics
        with self.writer.as_default():
            # Training metrics
            if 'loss' in logs:
                tf.summary.scalar('epoch_loss', logs['loss'], step=epoch)
            if 'accuracy' in logs:
                tf.summary.scalar('epoch_accuracy', logs['accuracy'], step=epoch)
            
            # Validation metrics
            if 'val_loss' in logs:
                tf.summary.scalar('epoch_val_loss', logs['val_loss'], step=epoch)
            if 'val_accuracy' in logs:
                tf.summary.scalar('val_accuracy', logs['val_accuracy'], step=epoch)
            
            # Learning rate
            if hasattr(self.model.optimizer, 'learning_rate'):
                current_lr = self.model.optimizer.learning_rate
                if hasattr(current_lr, 'numpy'):
                    lr_value = current_lr.numpy()
                else:
                    lr_value = float(current_lr)
                tf.summary.scalar('epoch_learning_rate', lr_value, step=epoch)
            
            # Per-class accuracy if available
            if self.validation_data:
                x_val, y_val = self.validation_data
                y_pred = self.model.predict(x_val, verbose=0)
                y_pred_classes = np.argmax(y_pred, axis=1)
                
                if len(y_val.shape) > 1:
                    y_true_classes = np.argmax(y_val, axis=1)
                else:
                    y_true_classes = y_val
                
                # Calculate per-class accuracy
                n_classes = len(np.unique(y_true_classes))
                for class_idx in range(n_classes):
                    class_mask = y_true_classes == class_idx
                    if np.sum(class_mask) > 0:
                        class_acc = np.mean(y_pred_classes[class_mask] == y_true_classes[class_mask])
                        tf.summary.scalar(f'class_{class_idx}_accuracy', class_acc, step=epoch)
            
        self.writer.flush()

# =============================================================================
# MULTI-CLASS CLASSIFICATION MODEL
# =============================================================================

def create_multiclass_dataset():
    """Create a multi-class classification dataset"""
    # Generate synthetic multi-class data
    X, y = make_classification(
        n_samples=5000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_classes=10,
        n_clusters_per_class=1,
        random_state=42
    )
    
    return X, y

def build_classification_model():
    """Build a neural network for classification with TensorBoard logging"""
    
    print("\n" + "="*60)
    print("BUILDING CLASSIFICATION MODEL WITH TENSORBOARD LOGGING")
    print("="*60)
    
    # Create dataset
    X, y = create_multiclass_dataset()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert labels to categorical
    y_train_cat = tf.keras.utils.to_categorical(y_train, 10)
    y_val_cat = tf.keras.utils.to_categorical(y_val, 10)
    y_test_cat = tf.keras.utils.to_categorical(y_test, 10)
    
    print(f"Training data shape: {X_train_scaled.shape}")
    print(f"Validation data shape: {X_val_scaled.shape}")
    print(f"Test data shape: {X_test_scaled.shape}")
    
    # Create the model
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu', input_shape=(20,), name='dense_1'),
        tf.keras.layers.Dropout(0.3, name='dropout_1'),
        tf.keras.layers.Dense(64, activation='relu', name='dense_2'),
        tf.keras.layers.Dropout(0.3, name='dropout_2'),
        tf.keras.layers.Dense(32, activation='relu', name='dense_3'),
        tf.keras.layers.Dropout(0.2, name='dropout_3'),
        tf.keras.layers.Dense(10, activation='softmax', name='output')
    ])
    
    # Compile with metrics that will be logged
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nModel Summary:")
    model.summary()
    
    # Create TensorBoard log directory
    log_dir = f"logs/fit/{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    os.makedirs(log_dir, exist_ok=True)
    
    # Create callbacks
    callbacks = [
        tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,  # Log weight histograms every epoch
            write_graph=True,
            write_images=True,
            update_freq='epoch',
            profile_batch=0  # Disable profiling to avoid issues
        ),
        DetailedTensorBoardCallback(log_dir, (X_val_scaled, y_val_cat)),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001
        )
    ]
    
    # Train the model
    print(f"\nStarting training... Logs will be saved to: {log_dir}")
    print("Run 'tensorboard --logdir logs/fit' to view training progress")
    
    history = model.fit(
        X_train_scaled, y_train_cat,
        batch_size=32,
        epochs=100,  # Will stop early if no improvement
        validation_data=(X_val_scaled, y_val_cat),
        callbacks=callbacks,
        verbose=1
    )
    
    # Final evaluation
    test_loss, test_accuracy = model.evaluate(X_test_scaled, y_test_cat, verbose=0)
    print(f"\nFinal Test Results:")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Log final test results
    with tf.summary.create_file_writer(log_dir).as_default():
        tf.summary.scalar('final_test_loss', test_loss, step=0)
        tf.summary.scalar('final_test_accuracy', test_accuracy, step=0)
    
    return model, history, log_dir

# =============================================================================
# REGRESSION MODEL WITH ADDITIONAL METRICS
# =============================================================================

def build_regression_model():
    """Build a regression model with comprehensive logging"""
    
    print("\n" + "="*60)
    print("BUILDING REGRESSION MODEL WITH TENSORBOARD LOGGING")
    print("="*60)
    
    # Generate regression data
    n_samples = 3000
    X = np.random.randn(n_samples, 10)
    # Create non-linear relationship
    y = (2 * X[:, 0] + 3 * X[:, 1] - X[:, 2] + 
         0.5 * X[:, 3] * X[:, 4] + 
         np.sin(X[:, 5]) + 
         0.1 * np.random.randn(n_samples))
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    # Scale the data
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)
    
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()
    
    # Build regression model
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation='relu', input_shape=(10,)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(1)
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae', 'mse']
    )
    
    # Create log directory for regression
    log_dir = f"logs/regression/{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    os.makedirs(log_dir, exist_ok=True)
    
    # Train the model
    history = model.fit(
        X_train_scaled, y_train_scaled,
        batch_size=32,
        epochs=50,
        validation_data=(X_val_scaled, y_val_scaled),
        callbacks=[
            tf.keras.callbacks.TensorBoard(
                log_dir=log_dir,
                histogram_freq=1,
                write_graph=True,
                update_freq='epoch'
            )
        ],
        verbose=1
    )
    
    print(f"Regression model logs saved to: {log_dir}")
    return model, history, log_dir

# =============================================================================
# MAIN EXECUTION FUNCTION
# =============================================================================

def main():
    """Main function to run all models and generate TensorBoard logs"""
    
    print("TensorFlow Model Training with Comprehensive TensorBoard Logging")
    print("=" * 80)
    
    # Build and train classification model
    class_model, class_history, class_log_dir = build_classification_model()
    
    # Build and train regression model
    reg_model, reg_history, reg_log_dir = build_regression_model()
    
    print("\n" + "="*80)
    print("TRAINING COMPLETED!")
    print("="*80)
    print("\nTo view TensorBoard:")
    print("1. Open terminal/command prompt")
    print("2. Navigate to your project directory")
    print("3. Run: tensorboard --logdir logs")
    print("4. Open http://localhost:6006 in your browser")
    print("\nAvailable log directories:")
    print(f"- Classification: {class_log_dir}")
    print(f"- Regression: {reg_log_dir}")
    print("\nMetrics logged include:")
    print("- Training/Validation Loss and Accuracy")
    print("- Per-class accuracy (class_0_accuracy, class_1_accuracy, etc.)")
    print("- Learning rate changes")
    print("- Weight histograms")
    print("- Final test results")

if __name__ == "__main__":
    main()
