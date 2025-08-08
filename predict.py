import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

# Load model and labels
model = load_model("sign_language_model.h5")

with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]

# Preprocess image
def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(64, 64))
    img = image.img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# Predict
img = preprocess_image(r'C:\Users\tanuj\OneDrive\Desktop\Sign-Language-Recognizer\dataset\asl_alphabet_test\Z\Z_test.jpg')  # Change as needed
prediction = model.predict(img)
print("Predicted:", labels[np.argmax(prediction)])
