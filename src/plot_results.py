# plot_results.py
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import os

# Paths
MODEL_PATH = "saved_model/brain_tumor_cnn.keras"
HISTORY_PATH = "saved_model/history.npy"
TEST_X_PATH = "saved_model/X_test.npy"
TEST_Y_PATH = "saved_model/y_test.npy"
LABELS_PATH = "saved_model/labels_dict.npy"

# Load model and history

model = tf.keras.models.load_model(MODEL_PATH)
history = np.load(HISTORY_PATH, allow_pickle=True).item()

# Plot Accuracy
plt.figure(figsize=(8,6))
plt.plot(history['accuracy'], label='Train Accuracy')
plt.plot(history['val_accuracy'], label='Validation Accuracy')
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.savefig("saved_model/accuracy_plot.png")
plt.show()

# Plot Loss
plt.figure(figsize=(8,6))
plt.plot(history['loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Validation Loss')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.savefig("saved_model/loss_plot.png")
plt.show()

# Load test data and labels
X_test = np.load(TEST_X_PATH)
y_test = np.load(TEST_Y_PATH)
labels_dict = np.load(LABELS_PATH, allow_pickle=True).item()
class_names = list(labels_dict.keys())

# Predictions
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.savefig("saved_model/confusion_matrix.png")
plt.show()

# Classification Report
print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))
