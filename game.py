import cv2
import mediapipe as mp
import random
import time
import winsound

# ---------------- CAMERA OPTIMIZATION ---------------- #
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

# ---------------- MEDIAPIPE ---------------- #
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
)
mp_draw = mp.solutions.drawing_utils

choices = ["Rock", "Paper", "Scissors"]

# ---------------- GAME SETTINGS ---------------- #
COUNTDOWN_TIME = 3
RESULT_TIME = 5

game_state = "COUNTDOWN"
state_start = time.time()

# ---------------- GAME DATA ---------------- #
user_move = "Waiting"
locked_move = None
ai_move = ""
result_text = ""
round_no = 1

user_score = 0
ai_score = 0
draws = 0

last_beep = 0

# ---------------- FUNCTIONS ---------------- #
def get_hand_gesture(lm):
    fingers = []
    fingers.append(1 if lm[4].x < lm[3].x else 0)
    for tip in [8, 12, 16, 20]:
        fingers.append(1 if lm[tip].y < lm[tip-2].y else 0)

    if fingers == [0,0,0,0,0]:
        return "Rock"
    elif fingers == [1,1,1,1,1]:
        return "Paper"
    elif fingers == [0,1,1,0,0]:
        return "Scissors"
    return None

def decide_winner(user, ai):
    global user_score, ai_score, draws
    if user == ai:
        draws += 1
        return "Draw"
    elif (user == "Rock" and ai == "Scissors") or \
         (user == "Paper" and ai == "Rock") or \
         (user == "Scissors" and ai == "Paper"):
        user_score += 1
        return "You Win"
    else:
        ai_score += 1
        return "AI Wins"

# ---------------- MAIN LOOP ---------------- #
while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    now = time.time()
    elapsed = now - state_start

    # ---------- HAND DETECTION ONLY WHEN NEEDED ---------- #
    if game_state == "COUNTDOWN" and locked_move is None:
        result = hands.process(rgb)
        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                move = get_hand_gesture(hand.landmark)
                if move:
                    user_move = move

    # ---------------- GAME STATES ---------------- #
    if game_state == "COUNTDOWN":
        remaining = int(COUNTDOWN_TIME - elapsed)

        if remaining > 0:
            cv2.putText(frame, f"Round {round_no}",
                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)
            cv2.putText(frame, str(remaining),
                        (280, 260), cv2.FONT_HERSHEY_SIMPLEX, 4, (0,255,255), 6)

            if remaining != last_beep:
                winsound.Beep(900, 120)
                last_beep = remaining

        else:
            locked_move = user_move
            ai_move = random.choice(choices)
            result_text = decide_winner(locked_move, ai_move)
            game_state = "RESULT"
            state_start = time.time()

    elif game_state == "RESULT":
        cv2.putText(frame, f"Your Move: {locked_move}",
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.putText(frame, f"AI Move: {ai_move}",
                    (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        cv2.putText(frame, f"Result: {result_text}",
                    (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255,255,0), 3)

        if elapsed > RESULT_TIME:
            round_no += 1
            user_move = "Waiting"
            locked_move = None
            game_state = "COUNTDOWN"
            state_start = time.time()
            last_beep = 0

    # ---------------- SCOREBOARD ---------------- #
    cv2.rectangle(frame, (420, 10), (630, 130), (40,40,40), -1)
    cv2.putText(frame, "SCORE",
                (480, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(frame, f"You: {user_score}",
                (440, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.putText(frame, f"AI : {ai_score}",
                (440, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
    cv2.putText(frame, f"Draw: {draws}",
                (440, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

    cv2.imshow("Rock Paper Scissors AI", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
