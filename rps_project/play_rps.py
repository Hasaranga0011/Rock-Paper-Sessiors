# play_rps.py
import cv2, json, numpy as np, random
from tensorflow.keras.models import load_model
from collections import deque

MODEL_PATH = "rps_model.h5"
CLASS_MAP = "class_indices.json"
IMG_SIZE = (64, 64)
BOX_SIZE = 300

def load_class_map(path):
    with open(path, 'r') as f:
        d = json.load(f)
    return {v:k for k,v in d.items()}

def decide_winner(player, comp):
    if player == comp:
        return "Tie"
    wins = {
        'rock':'scissors',
        'scissors':'paper',
        'paper':'rock'
    }
    return "You Win" if wins[player] == comp else "You Lose"

model = load_model(MODEL_PATH)
class_map = load_class_map(CLASS_MAP)
print("Classes:", class_map)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

pred_history = deque(maxlen=15)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    x1 = w//2 - BOX_SIZE//2
    y1 = h//2 - BOX_SIZE//2
    x2 = x1 + BOX_SIZE
    y2 = y1 + BOX_SIZE
    roi = frame[y1:y2, x1:x2]
    img = cv2.resize(roi, IMG_SIZE)
    img = img.astype('float32')/255.0
    inp = np.expand_dims(img, axis=0)
    preds = model.predict(inp)[0]
    idx = preds.argmax()
    player_label = class_map[idx]
    pred_history.append(player_label)
    if len(pred_history) > 0:
        player_vote = max(set(pred_history), key=pred_history.count)
    else:
        player_vote = "Unclear"

    # Debug: print prediction probabilities
    print({class_map[i]: round(float(preds[i]), 2) for i in range(len(preds))})

    comp_move = random.choice(list(class_map.values()))
    result = decide_winner(player_vote, comp_move)

    cv2.rectangle(frame, (x1,y1),(x2,y2),(255,0,0),2)
    cv2.putText(frame, f"You: {player_vote}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0),2)
    cv2.putText(frame, f"Comp: {comp_move}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255),2)
    cv2.putText(frame, f"Result: {result}", (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,200,255),2)
    # Show prediction probabilities on screen
    prob_text = ' | '.join([f'{class_map[i]}: {round(float(preds[i]),2)}' for i in range(len(preds))])
    cv2.putText(frame, prob_text, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    cv2.imshow("Rock Paper Scissors", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
