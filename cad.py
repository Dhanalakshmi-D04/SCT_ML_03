import os
DATA_DIR = os.path.join(os.path.dirname(__file__), 'dataset/test_set')

import cv2
import numpy as np
from skimage.feature import hog
from skimage.color import rgb2gray
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm

IMG_SIZE = (128, 64)

DATA_DIR = 'dataset/test_set'
CATEGORIES = ['cats', 'dogs']

def extract_features(data_dir, categories):
    features = []
    labels = []

    for label, category in enumerate(categories):
        folder_path = os.path.join(data_dir, category)
        for filename in tqdm(os.listdir(folder_path), desc=f"Processing {category}"):
            file_path = os.path.join(folder_path, filename)
            try:
                img = cv2.imread(file_path)
                img = cv2.resize(img, IMG_SIZE)
                gray = rgb2gray(img)
                
                hog_features = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                                   cells_per_block=(2, 2), block_norm='L2-Hys')
                features.append(hog_features)
                labels.append(label)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
    return np.array(features), np.array(labels)

X, y = extract_features(DATA_DIR, CATEGORIES)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = SVC(kernel='linear', C=1.0)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\n✅ Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=CATEGORIES))
print(f"✅ Accuracy: {acc:.2%}")
