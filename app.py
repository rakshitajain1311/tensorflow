import tensorflow as tf
from tensorflow import keras
import numpy as np
from datetime import datetime
import os

# IMPORTANT: Use /logs directory for Katonic TensorBoard
KATONIC_LOG_BASE = "/logs"

print("="*60)
print("TENSORFLOW TRAINING FOR KATONIC TENSORBOARD")
# CHANGED: Updated to your current TensorBoard URL
print(f"TensorBoard URL: https://qa-org2.katonic.ai/tensorflow/asa-94652e08-d772-40b6-8aac-b232d00c9899/tensorboard/")
print(f"Log directory: {KATONIC_LOG_BASE}")
print("="*60)

# Step 1: Load and prepare the MNIST dataset
print("\n1. Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalize pixel values
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Reshape the data
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# Convert labels to categorical
y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)

print(f"   Training data shape: {x_train.shape}")
print(f"   Test data shape: {x_test.shape}")

# Step 2: Create log directory with descriptive name
run_name = datetime.now().strftime("%Y%m%d-%H%M%S") + "-mnist-cnn"
log_dir = f"{KATONIC_LOG_BASE}/fit/{run_name}"
print(f"\n2. Creating log directory: {log_dir}")
os.makedirs(log_dir, exist_ok=True)

# Step 3: Create the CNN model
print("\n3. Building CNN model...")
model = keras.Sequential([
    keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1), name='conv1'),
    keras.layers.MaxPooling2D((2, 2), name='pool1'),
    keras.layers.Conv2D(64, (3, 3), activation='relu', name='conv2'),
    keras.layers.MaxPooling2D((2, 2), name='pool2'),
    keras.layers.Flatten(name='flatten'),
    keras.layers.Dropout(0.5, name='dropout'),
    keras.layers.Dense(64, activation='relu', name='dense1'),
    keras.layers.Dense(10, activation='softmax', name='output')
])

model.summary()

# Step 4: Compile the model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Step 5: Create comprehensive TensorBoard callback
print("\n4. Setting up TensorBoard callbacks...")
tensorboard_callback = keras.callbacks.TensorBoard(
    log_dir=log_dir,
    histogram_freq=1,        # Log weight histograms
    write_graph=True,        # Visualize the graph
    write_images=True,       # Log model weights as images
    update_freq='epoch',     # Log every epoch
    profile_batch='10,20'    # Profile batches 10-20
)

# Custom callback for additional metrics and visualizations
class KatonicTensorBoardCallback(keras.callbacks.Callback):
    def __init__(self, log_dir):
        super().__init__()
        self.writer = tf.summary.create_file_writer(log_dir + '/custom_metrics')
        
    def on_epoch_end(self, epoch, logs=None):
        with self.writer.as_default():
            # Log learning rate
            if hasattr(self.model.optimizer, 'learning_rate'):
                if hasattr(self.model.optimizer.learning_rate, 'numpy'):
                    lr = self.model.optimizer.learning_rate.numpy()
                else:
                    lr = self.model.optimizer.learning_rate
                tf.summary.scalar('learning_rate', lr, step=epoch)
            
            # Every 3 epochs, log prediction samples
            if epoch % 3 == 0:
                # Get predictions on test subset
                test_sample = x_test[:100]
                test_labels = y_test[:100]
                predictions = self.model.predict(test_sample, verbose=0)
                
                # Calculate per-class accuracy
                pred_classes = np.argmax(predictions, axis=1)
                true_classes = np.argmax(test_labels, axis=1)
                
                for class_id in range(10):
                    class_mask = true_classes == class_id
                    if np.any(class_mask):
                        class_acc = np.mean(pred_classes[class_mask] == class_id)
                        tf.summary.scalar(f'class_{class_id}_accuracy', class_acc, step=epoch)
                
                # Log confusion matrix data
                confusion_data = tf.math.confusion_matrix(true_classes, pred_classes)
                tf.summary.text('confusion_matrix', tf.as_string(confusion_data), step=epoch)
                
                # Create visualization of predictions
                self.log_prediction_samples(test_sample[:25], predictions[:25], test_labels[:25], epoch)
            
            self.writer.flush()
    
    def log_prediction_samples(self, images, predictions, labels, epoch):
        """Create a grid showing predictions vs actual"""
        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(5, 5, figsize=(12, 12))
        axes = axes.flatten()
        
        pred_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(labels, axis=1)
        
        for i, ax in enumerate(axes):
            if i < len(images):
                ax.imshow(images[i].squeeze(), cmap='gray')
                pred = pred_classes[i]
                true = true_classes[i]
                confidence = np.max(predictions[i]) * 100
                
                color = 'green' if pred == true else 'red'
                ax.set_title(f'Pred: {pred} ({confidence:.1f}%)\nTrue: {true}', 
                           color=color, fontsize=10)
            ax.axis('off')
        
        plt.suptitle(f'Predictions at Epoch {epoch}', fontsize=14)
        plt.tight_layout()
        
        # Convert plot to image tensor
        import io
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        plt.close(fig)
        buf.seek(0)
        
        image = tf.image.decode_png(buf.getvalue(), channels=4)
        image = tf.expand_dims(image, 0)
        
        with self.writer.as_default():
            tf.summary.image("prediction_grid", image, step=epoch)

custom_callback = KatonicTensorBoardCallback(log_dir)

# Additional callbacks
checkpoint_callback = keras.callbacks.ModelCheckpoint(
    filepath=log_dir + '/best_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

# Step 6: Log initial information
with tf.summary.create_file_writer(log_dir + '/setup').as_default():
    setup_text = f"""
    # Training Configuration
    
    **Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    **Model**: CNN for MNIST Classification
    **Dataset**: MNIST (60k train, 10k test)
    
    ## Architecture
    - Conv2D(32) → MaxPool2D
    - Conv2D(64) → MaxPool2D  
    - Flatten → Dropout(0.5)
    - Dense(64) → Dense(10)
    
    ## Training Parameters
    - Optimizer: Adam
    - Batch Size: 128
    - Epochs: 15 (with early stopping)
    - Validation Split: 10%
    
    ## Environment
    - Platform: Katonic AI
    - TensorFlow: {tf.__version__}
    - Log Directory: {log_dir}
    """
    tf.summary.text('configuration', setup_text, step=0)

# Step 7: Train the model
print("\n5. Starting training...")
print("-"*60)

history = model.fit(
    x_train, y_train,
    batch_size=128,
    epochs=2,
    validation_split=0.1,
    callbacks=[
        tensorboard_callback,
        custom_callback,
        checkpoint_callback,
        early_stopping
    ],
    verbose=1
)

# Step 8: Evaluate on test set
print("\n6. Evaluating model...")
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

# Step 9: Log final results
with tf.summary.create_file_writer(log_dir + '/final_metrics').as_default():
    tf.summary.scalar('final_test_accuracy', test_accuracy, step=0)
    tf.summary.scalar('final_test_loss', test_loss, step=0)
    
    # Log training history summary
    history_text = f"""
    # Training Complete!
    
    ## Final Results
    - **Test Accuracy**: {test_accuracy:.4f}
    - **Test Loss**: {test_loss:.4f}
    
    ## Training History
    - **Best Val Accuracy**: {max(history.history['val_accuracy']):.4f}
    - **Final Train Accuracy**: {history.history['accuracy'][-1]:.4f}
    - **Total Epochs**: {len(history.history['accuracy'])}
    
    ## Model saved at:
    `{log_dir}/best_model.h5`
    """
    tf.summary.text('training_summary', history_text, step=0)

# Step 10: Create a marker file to confirm completion
completion_marker = f"{log_dir}/training_complete.txt"
with open(completion_marker, 'w') as f:
    f.write(f"Training completed at {datetime.now()}\n")
    f.write(f"Test Accuracy: {test_accuracy:.4f}\n")

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Loss: {test_loss:.4f}")
print(f"\nLogs written to: {log_dir}")
print(f"\n✓ Check your TensorBoard at:")
# CHANGED: Updated to your current TensorBoard URL
print(f"  https://qa-org2.katonic.ai/tensorflow/asa-94652e08-d772-40b6-8aac-b232d00c9899/tensorboard/")
print(f"\n✓ You should see a new run: {run_name}")
print("="*60)
