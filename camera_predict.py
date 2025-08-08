import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from collections import deque
#constants
pred_history = deque(maxlen=10)
stable_label = ""
stable_counter = 0
# Load trained model
model = tf.keras.models.load_model("sign_language_model.h5")

# Load labels
with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f]

# Image size used during training
img_width, img_height = 64, 64

# Start video capture
cap = cv2.VideoCapture(0)

# For stability: store predictions over last N frames
pred_history = []
history_size = 20

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame (mirror image)
    frame = cv2.flip(frame, 1)

    # Define Region of Interest (ROI) box (adjust as needed)
    x1, y1, x2, y2 = 100, 100, 300, 300
    roi = frame[y1:y2, x1:x2]

    # Preprocess ROI for model
    roi_resized = cv2.resize(roi, (img_width, img_height))
    roi_normalized = roi_resized.astype("float32") / 255.0
    roi_expanded = np.expand_dims(roi_normalized, axis=0)  # Shape: (1, 64, 64, 3)
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_equalized = cv2.equalizeHist(roi_gray)
    roi_colored = cv2.cvtColor(roi_equalized, cv2.COLOR_GRAY2BGR)
    roi_resized = cv2.resize(roi_colored, (img_width, img_height))
    roi_normalized = roi_resized.astype("float32") / 255.0
    roi_expanded = np.expand_dims(roi_normalized, axis=0)
    roi = cv2.resize(roi, (64, 64))
    roi = roi.astype('float32') / 255.0
    roi = np.expand_dims(roi, axis=0)


    # Make prediction
    prediction = model.predict(roi_expanded, verbose=0)
    pred_index = np.argmax(prediction[0])
    pred_label = labels[pred_index]
    confidence = np.max(prediction[0])

    # Store prediction history
    pred_history.append(pred_label)
    if len(pred_history) > history_size:
        pred_history.pop(0)

    # Show the most common prediction in history
    final_prediction = max(set(pred_history), key=pred_history.count)
    # Confidence filter
    if confidence < 0.6:
        final_prediction = "Uncertain"
    else:
        final_prediction = max(set(pred_history), key=pred_history.count)

    # Stability logic
    if final_prediction == stable_label:
        stable_counter += 1
    else:
        stable_label = final_prediction
        stable_counter = 1

    if stable_counter >= 5:
        display_label = stable_label
    else:
        display_label = "..."

    # Draw ROI box and prediction
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, f"{final_prediction} ({confidence:.2f})", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Show frame
    cv2.imshow("Sign Language Prediction", frame)

    # Exit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

