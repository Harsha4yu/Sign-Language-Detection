import tensorflow as tf
import cv2
import numpy as np

# Load the trained model (you can change the model path if necessary)
model = tf.keras.models.load_model('my_model.keras')  # Change to your model path

# Define the input size based on your model architecture
input_size = (64, 64)  # Example size, change according to your model

# Dictionary of sign language labels (adjust according to your dataset)
labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

# Preprocessing the input image (resize and normalize)
def preprocess_image(image):
    # Resize image to match the input size of the model
    image_resized = cv2.resize(image, input_size)
    
    # Normalize image (optional, depending on the preprocessing during training)
    image_normalized = image_resized.astype('float32') / 255.0  # Normalize to [0,1]
    
    # Add batch dimension (because the model expects a batch of images)
    image_batch = np.expand_dims(image_normalized, axis=0)
    
    return image_batch

# Prediction function
def predict_sign_language(image):
    # Preprocess the input image
    processed_image = preprocess_image(image)
    
    # Get the prediction from the model
    prediction = model.predict(processed_image)
    
    # Get the predicted class index (highest probability)
    predicted_class = np.argmax(prediction, axis=1)
    
    # Return the predicted label
    return labels[predicted_class[0]]

# Example usage (for webcam or image input)
# If you're using a webcam for live detection:
cap = cv2.VideoCapture(0)  # Open webcam

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Flip the frame horizontally for better visualization
    frame = cv2.flip(frame, 1)
    
    # Make the prediction
    predicted_label = predict_sign_language(frame)
    
    # Display the predicted label on the frame
    cv2.putText(frame, f"Prediction: {predicted_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Show the frame
    cv2.imshow("Sign Language Detection", frame)
    
    # Break loop on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close the window
cap.release()
cv2.destroyAllWindows()

