import cv2
import mediapipe as mp

# Initialize webcam
capture = cv2.VideoCapture(0)

mpHands = mp.solutions.hands
mpDraw = mp.solutions.drawing_utils  # To draw landmarks
hands = mpHands.Hands()

while True:
    success, img = capture.read()
    if not success:
        print("Failed to grab frame")
        break

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    # If hands are detected, we draw landmarks on the original image
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

    # Showcase of the processed frame
    cv2.imshow("Hand Tracking", img)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()
