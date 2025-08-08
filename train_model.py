import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.layers import Dropout

# Dataset directory
dataset_dir = 'dataset'

# Image dimensions
img_width, img_height = 64, 64
batch_size = 32

# Data generator

# Create datagen objects
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=False
)

test_datagen = ImageDataGenerator(rescale=1./255)

# Load the data
import os

root_dir = r'C:\Users\tanuj\OneDrive\Desktop\Sign-Language-Recognizer\dataset\asl_alphabet_train'
print("Folders inside asl_alphabet_train:")
print(os.listdir(root_dir))

train_generator = train_datagen.flow_from_directory(
    r'C:\Users\tanuj\OneDrive\Desktop\Sign-Language-Recognizer\dataset\asl_alphabet_train',
    target_size=(64, 64),  # use your image size
    batch_size=32,
    class_mode='categorical'
)
print(train_generator.class_indices)

validation_generator = test_datagen.flow_from_directory(
    r'C:\Users\tanuj\OneDrive\Desktop\Sign-Language-Recognizer\dataset\asl_alphabet_test',
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical'
)


# Save labels
labels = list(train_generator.class_indices.keys())
with open("labels.txt", "w") as f:
    for label in labels:
        f.write(label + "\n")
        print(train_generator.class_indices)
        


# Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(img_width, img_height, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(labels), activation='softmax')
])


model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=20
)
print(train_generator.class_indices)

# Save model
model.save("sign_language_model.h5")

