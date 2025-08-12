import os
import cv2
import numpy as np
import mediapipe as mp
from function import *  # Assuming mediapipe_detection and other functions are imported here
from time import sleep

# Initialize Mediapipe Hands
mp_hands = mp.solutions.hands

# Loop through actions
for action in actions:
    # Loop through sequences aka videos
    for sequence in range(no_sequences):
        # Loop through video length aka sequence length
        for frame_num in range(sequence_length):
            # Construct the image path
            image_path = 'Image/{}/{}.png'.format(action, sequence)
            
            # Debug: Print absolute image path
            absolute_path = os.path.abspath(image_path)
            print(f"Trying to load image from: {absolute_path}")
            
            # Read the image from the path
            frame = cv2.imread(image_path)

            # Check if the image was loaded successfully
            if frame is None:
                print(f"Failed to load image: {absolute_path}")
                continue  # Skip this loop iteration if the image is not loaded

            # Initialize hands model
            with mp_hands.Hands(
                model_complexity=0,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            ) as hands:
                # Make detections
                image, results = mediapipe_detection(frame, hands)

                # Check if the image is still valid after detection
                if image is None:
                    print(f"Failed to process frame for action: {action}, sequence: {sequence}")
                    continue

                # Draw landmarks
                draw_styled_landmarks(image, results)
                
                # Apply wait logic for the first frame
                if frame_num == 0:
                    cv2.putText(image, 'STARTING COLLECTION', (120, 200), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4, cv2.LINE_AA)
                    cv2.putText(image, f'Collecting frames for {action} Video Number {sequence}', (15, 12), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    # Show to screen
                    cv2.imshow('OpenCV Feed', image)
                    cv2.waitKey(200)
                else: 
                    cv2.putText(image, f'Collecting frames for {action} Video Number {sequence}', (15, 12), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    # Show to screen
                    cv2.imshow('OpenCV Feed', image)
                
                # Export keypoints
                keypoints = extract_keypoints(results)
                npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
                np.save(npy_path, keypoints)

                # Break gracefully
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break

cv2.destroyAllWindows()




