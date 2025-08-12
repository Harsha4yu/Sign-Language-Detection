from function import *
from keras.utils import to_categorical
from keras.models import model_from_json
from keras.layers import LSTM, Dense
from keras.callbacks import TensorBoard
import cv2
import numpy as np
import mediapipe as mp

# Load the model
json_file = open("model.json", "r")
model_json = json_file.read()
json_file.close()
model = model_from_json(model_json)
model.load_weights("model.h5")

# Define colors for visualization
colors = [(245, 117, 16)] * 20
print("Number of colors:", len(colors))

# Define a function to visualize the probabilities of each action
def prob_viz(res, actions, input_frame, colors, threshold):
    output_frame = input_frame.copy()
    for num, prob in enumerate(res):
        cv2.rectangle(output_frame, (0, 60 + num * 40), (int(prob * 100), 90 + num * 40), colors[num], -1)
        cv2.putText(output_frame, actions[num], (0, 85 + num * 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    return output_frame

# Initialize variables
sequence = []
sentence = []
accuracy = []
predictions = []
threshold = 0.6  # Lower threshold to detect weaker predictions

cap = cv2.VideoCapture(0)

# Set mediapipe model
mp_hands = mp.solutions.hands
with mp_hands.Hands(model_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        cropframe = frame[40:400, 0:300]
        frame = cv2.rectangle(frame, (0, 40), (300, 400), 255, 2)

        # Make detections using mediapipe
        image, results = mediapipe_detection(cropframe, hands)
        
        # Extract keypoints and add to sequence
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:]

        try:
            if len(sequence) == 30:
                res = model.predict(np.expand_dims(sequence, axis=0))[0]
                
                # Print the predictions for debugging
                print("Predictions:", res)
                print("Predicted class:", actions[np.argmax(res)])
                predictions.append(np.argmax(res))

                # Prediction logic and visualization
                if np.unique(predictions[-10:])[0] == np.argmax(res):
                    if res[np.argmax(res)] > threshold:
                        if len(sentence) > 0:
                            if actions[np.argmax(res)] != sentence[-1]:
                                sentence.append(actions[np.argmax(res)])
                                accuracy.append(str(res[np.argmax(res)] * 100))
                        else:
                            sentence.append(actions[np.argmax(res)])
                            accuracy.append(str(res[np.argmax(res)] * 100))

                # Maintain only the last predicted action and accuracy
                if len(sentence) > 1:
                    sentence = sentence[-1:]
                    accuracy = accuracy[-1:]

                # Visualize the prediction probabilities
                frame = prob_viz(res, actions, frame, colors, threshold)

        except Exception as e:
            # Handle any exception that occurs during predictions
            pass

        # Display the current sentence and accuracy on the frame
        cv2.rectangle(frame, (0, 0), (300, 40), (245, 117, 16), -1)
        cv2.putText(frame, "Output: - " + ' '.join(sentence) + ''.join(accuracy), (3, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        # Show the frame to the user
        cv2.imshow('OpenCV Feed', frame)

        # Exit the loop gracefully when 'q' is pressed
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
