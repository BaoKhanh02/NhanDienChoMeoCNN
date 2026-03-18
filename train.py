import os
import pickle
from os import listdir

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.applications import VGG16
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, Flatten, Input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ===== ĐƯỜNG DẪN DATA =====
raw_folder = r'C:\Users\khanh\Downloads\NhanDienChoMeoCNN\data'

# ===== SAVE DATA =====
def save_data():
    dest_size = (128, 128)
    print("Bắt đầu xử lý ảnh...")

    pixels = []
    labels = []

    for folder in listdir(raw_folder):
        folder_path = os.path.join(raw_folder, folder)

        if not os.path.isdir(folder_path):
            continue

        print("Folder =", folder)

        for file in listdir(folder_path):
            file_path = os.path.join(folder_path, file)

            img = cv2.imread(file_path)
            if img is None:
                continue

            img = cv2.resize(img, dest_size)
            pixels.append(img)
            labels.append(folder)

    pixels = np.array(pixels)
    labels = np.array(labels)

    # Encode label
    encoder = LabelBinarizer()
    labels = encoder.fit_transform(labels)

    # Save
    with open('pix.data', 'wb') as f:
        pickle.dump((pixels, labels), f)

    print("Đã lưu dữ liệu!")

# ===== LOAD DATA =====
def load_data():
    with open('pix.data', 'rb') as f:
        pixels, labels = pickle.load(f)

    print("Pixels shape:", pixels.shape)
    print("Labels shape:", labels.shape)

    return pixels, labels

# ===== CHẠY =====
save_data()
X, Y = load_data()

# ===== CHIA DATA =====
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# ===== MODEL =====
def get_model():
    base_model = VGG16(weights='imagenet', include_top=False)

    for layer in base_model.layers:
        layer.trainable = False

    input_layer = Input(shape=(128, 128, 3))
    x = base_model(input_layer)

    x = Flatten()(x)
    x = Dense(4096, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(4096, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=input_layer, outputs=output)

    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model

model = get_model()
model.summary()

# ===== CALLBACK =====
checkpoint = ModelCheckpoint(
    "weights-{epoch:02d}-{val_accuracy:.2f}.hdf5",
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

# ===== DATA AUGMENTATION =====
aug = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.2, 1.5],
    fill_mode="nearest"
)

aug_val = ImageDataGenerator(rescale=1.0 / 255)

# ===== TRAIN =====
history = model.fit(
    aug.flow(X_train, Y_train, batch_size=32),
    epochs=50,
    validation_data=aug_val.flow(X_test, Y_test, batch_size=32),
    callbacks=[checkpoint]
)

# ===== SAVE MODEL =====
model.save("vggmodel.h5")

print("Train xong!")
