import cv2
import mediapipe as mp
import numpy as np
import pickle
import json
import random
import time

# === Charger le modèle de reconnaissance des signes ===
model_dict = pickle.load(open("model.p", "rb"))
model = model_dict["model"]

# === Charger les questions JSON ===
with open("questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

random.shuffle(questions)  # mélanger les questions

# === Setup Mediapipe ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.3)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
SIGN_COOLDOWN = 1.0  # délai pour relancer la détection
last_sign_time = 0

score = 0

def detect_sign(frame):
    """Détecte le signe de main et retourne la lettre prédite."""
    global last_sign_time
    if time.time() - last_sign_time < SIGN_COOLDOWN:
        return None

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]  # on prend uniquement une main
        data_aux = []
        for lm in hand_landmarks.landmark:
            data_aux.append(lm.x)
            data_aux.append(lm.y)

        # Prédiction
        try:
            prediction = model.predict([np.asarray(data_aux)])
            last_sign_time = time.time()
            return prediction[0]
        except Exception as e:
            print(f"⚠️ Erreur de prédiction : {e}")
            return None
    return None

# === Boucle du quiz ===
for idx, q in enumerate(questions, 1):
    print(f"\n📌 Question {idx}: {q['question']}")
    for opt in q["options"]:
        print(opt)

    answered = False
    while not answered:
        ret, frame = cap.read()
        if not ret:
            continue

        detected = detect_sign(frame)
        if detected is not None:
            detected = detected.upper()
            if detected in ["A", "B", "C", "D"]:
                answered = True
                if detected == q["answer"]:
                    print(f"✅ Correct ! Tu as fait {detected}")
                    score += 1
                else:
                    print(f"❌ Faux ! Tu as fait {detected}. La bonne réponse était {q['answer']}")

        # Affichage de la caméra
        cv2.putText(frame, "Fais ton signe: A/B/C/D", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow("Quiz Handsign", frame)
        if cv2.waitKey(5) & 0xFF == 27:  # Échap pour quitter
            print("👋 Quiz interrompu par l'utilisateur")
            cap.release()
            cv2.destroyAllWindows()
            exit()

# --- Résultat final ---
print(f"\n🏆 Quiz terminé ! Score : {score}/{len(questions)}")
cap.release()
cv2.destroyAllWindows()
