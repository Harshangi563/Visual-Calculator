from flask import Flask, render_template, Response
import cv2
import mediapipe as mp
import time
import keyboard

app = Flask(__name__)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

digit_buffer = ""
first_number = None
second_number = None
operation = None
last_result = ""
result_ready = False

def count_fingers(hand_landmarks, handedness_label):
    fingers = 0
    tip_ids = [mp_hands.HandLandmark.INDEX_FINGER_TIP,
               mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
               mp_hands.HandLandmark.RING_FINGER_TIP,
               mp_hands.HandLandmark.PINKY_TIP]

    for tip_id in tip_ids:
        if hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[tip_id - 2].y:
            fingers += 1

    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]

    if handedness_label == 'Right' and thumb_tip.x < thumb_ip.x:
        fingers += 1
    elif handedness_label == 'Left' and thumb_tip.x > thumb_ip.x:
        fingers += 1

    return fingers if fingers <= 5 else -1

def gen_frames():
    global digit_buffer, first_number, second_number, operation, result_ready, last_result
    cap = cv2.VideoCapture(0)

    last_gesture_time = 0
    cooldown = 1.2

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        detected_counts = []

        if results.multi_hand_landmarks and results.multi_handedness:
            for lm, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = handedness.classification[0].label
                count = count_fingers(lm, label)
                mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
                if 0 <= count <= 5:
                    detected_counts.append(count)

        current_time = time.time()

        # Buffer single hand number
        if len(detected_counts) == 1 and current_time - last_gesture_time > cooldown:
            digit_buffer += str(detected_counts[0])
            last_gesture_time = current_time

        # Detect operation
        if len(detected_counts) == 2 and current_time - last_gesture_time > cooldown:
            c1, c2 = detected_counts[:2]

            if c1 == 0 and c2 == 0:
                operation = 'modulus'
            elif c1 == 0 and c2 in [1, 2, 3, 4, 5]:
                operation = ['add', 'subtract', 'multiply', 'divide', 'power'][c2 - 1]
            elif c2 == 0 and c1 in [1, 2, 3, 4, 5]:
                operation = ['add', 'subtract', 'multiply', 'divide', 'power'][c1 - 1]

            last_gesture_time = current_time

        # Keyboard input
        if keyboard.is_pressed('f') and digit_buffer:
            first_number = int(digit_buffer)
            digit_buffer = ""
            time.sleep(0.3)
        elif keyboard.is_pressed('s') and digit_buffer:
            second_number = int(digit_buffer)
            digit_buffer = ""
            time.sleep(0.3)

        if keyboard.is_pressed('a'): operation = 'add'
        if keyboard.is_pressed('x'): operation = 'subtract'
        if keyboard.is_pressed('m'): operation = 'multiply'
        if keyboard.is_pressed('d'): operation = 'divide'
        if keyboard.is_pressed('o'): operation = 'modulus'
        if keyboard.is_pressed('p'): operation = 'power'

        # Perform calculation
        if not result_ready and first_number is not None and second_number is not None and operation:
            result = None
            if operation == 'add':
                result = first_number + second_number
            elif operation == 'subtract':
                result = first_number - second_number
            elif operation == 'multiply':
                result = first_number * second_number
            elif operation == 'divide':
                result = round(first_number / second_number, 2) if second_number != 0 else "Error"
            elif operation == 'modulus':
                result = first_number % second_number
            elif operation == 'power':
                result = first_number ** second_number

            last_result = f"{first_number} {operation} {second_number} = {result}"
            result_ready = True

        if keyboard.is_pressed('r'):
            digit_buffer = ""
            first_number = None
            second_number = None
            operation = None
            result_ready = False
            last_result = ""
            time.sleep(0.5)

        # Display info
        cv2.putText(frame, f"Buffer: {digit_buffer}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"First: {first_number}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 255), 2)
        cv2.putText(frame, f"Second: {second_number}", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 255), 2)
        if result_ready:
            cv2.putText(frame, last_result, (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)
