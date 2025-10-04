import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from utils import make_labels_dict, show_random_images_cv2, load_data_binary
import os
import numpy as np


Train_path = "./Training"
Test_path  = "./Testing"
image_size = (128,128)
batch_size = 32
epochs = 20

# Labels
labels_dict = make_labels_dict(Train_path)
num_classes = len(labels_dict)

# Show Sample Images
show_random_images_cv2(Train_path, num_images=10, image_size=image_size)

# Load Data
X_train, y_train = load_data_binary([Train_path], labels_dict, image_size, augment=False)
X_test, y_test   = load_data_binary([Test_path], labels_dict, image_size, augment=False)

# Attention Block
def attention_block(inputs):
    x = layers.Conv2D(inputs.shape[-1], (1,1), activation='sigmoid')(inputs)
    x = layers.Multiply()([inputs, x])
    return x

# Build CNN Model
def build_cnn(input_shape=(128,128,3), num_classes=4):
    inputs = layers.Input(shape=input_shape)
    
    x = layers.Conv2D(32, (3,3), padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    
    x = layers.Conv2D(64, (3,3), padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    
    x = layers.Conv2D(128, (3,3), padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.3)(x)
    
    x = attention_block(x)
    
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.5)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return models.Model(inputs=inputs, outputs=outputs)

# Compile & Train
model = build_cnn(input_shape=(128,128,3), num_classes=num_classes)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])
model.summary()

callbacks_list = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=epochs,
    batch_size=batch_size,
    callbacks=callbacks_list,
    shuffle=True
)
os.makedirs("saved_model", exist_ok=True)
model.save("saved_model/brain_tumor_cnn.keras")
np.save("saved_model/history.npy", history.history)
print("Model and history saved successfully!")

np.save("saved_model/X_test.npy", X_test)
np.save("saved_model/y_test.npy", y_test)
np.save("saved_model/labels_dict.npy", labels_dict)
print("Test data and labels saved for plotting!")
