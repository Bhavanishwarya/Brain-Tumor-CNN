import os
import cv2
import numpy as np
import random
from sklearn.preprocessing import OneHotEncoder

def make_labels_dict(dataset_path):
    """Create dictionary mapping folder names to integer labels."""
    labels = {}
    i = 0
    for folder in os.listdir(dataset_path):
        folder_dir = os.path.join(dataset_path, folder)
        if os.path.isdir(folder_dir):
            labels[folder.lower()] = i
            i += 1
    return labels

def show_random_images_cv2(base_dir, num_images=12, image_size=(128, 128)):
    """Display random images from dataset."""
    image_paths = []
    for folder in os.listdir(base_dir):
        folder_path = os.path.join(base_dir, folder)
        if os.path.isdir(folder_path):
            for img_file in os.listdir(folder_path):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    image_paths.append(os.path.join(folder_path, img_file))

    selected = random.sample(image_paths, min(num_images, len(image_paths)))

    import matplotlib.pyplot as plt
    cols = 4
    rows = (len(selected) + cols - 1) // cols
    plt.figure(figsize=(cols * 3, rows * 3))

    for i, img_path in enumerate(selected):
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, image_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.subplot(rows, cols, i + 1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(os.path.basename(os.path.dirname(img_path)))

    plt.tight_layout()
    plt.show()

def load_data_binary(dataset_paths, labels_dict, image_size=(128,128), augment=False):
    """Load images and labels, optionally augment."""
    X, y = [], []
    for dataset_path in dataset_paths:
        for folder in os.listdir(dataset_path):
            folder_lower = folder.lower()
            if folder_lower not in labels_dict:
                continue
            label = labels_dict[folder_lower]
            folder_path = os.path.join(dataset_path, folder)
            for img_file in os.listdir(folder_path):
                if not img_file.lower().endswith((".png",".jpg",".jpeg")):
                    continue
                img_path = os.path.join(folder_path, img_file)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = cv2.resize(img, image_size)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                X.append(img)
                y.append(label)

                if augment:
                    X.append(cv2.flip(img,1))
                    y.append(label)
                    for angle in [15, -15]:
                        M = cv2.getRotationMatrix2D((image_size[0]//2, image_size[1]//2), angle, 1)
                        X.append(cv2.warpAffine(img, M, image_size))
                        y.append(label)

    X = np.array(X, dtype="float32") / 255.0
    y = np.array(y, dtype="float32").reshape(-1, 1)

    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    y = encoder.fit_transform(y)

    X = np.array(X, dtype="float32")
    return X, y
