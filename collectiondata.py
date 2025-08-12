import os
import cv2

cap = cv2.VideoCapture(0)
directory = 'Image/'

# List of all alphabet directories to check and create if they do not exist
alphabet_dirs = ['A', 'B', 'C', 'D']

# Ensure all directories exist
for dir_name in alphabet_dirs:
    path = os.path.join(directory, dir_name)
    if not os.path.exists(path):
        os.makedirs(path)

while True:
    _, frame = cap.read()

    count = {letter: len(os.listdir(os.path.join(directory, letter))) for letter in alphabet_dirs}

    row = frame.shape[1]
    col = frame.shape[0]
    cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)
    cv2.imshow("data", frame)
    cv2.imshow("ROI", frame[40:400, 0:300])

    frame = frame[40:400, 0:300]
    interrupt = cv2.waitKey(10)

    for letter in alphabet_dirs:
        if interrupt & 0xFF == ord(letter.lower()):
            cv2.imwrite(os.path.join(directory, letter, f'{count[letter]}.png'), frame)

cap.release()
cv2.destroyAllWindows()
