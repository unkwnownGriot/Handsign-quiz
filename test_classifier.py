import cv2
import mediapipe as mp
import pickle
import numpy as np

# === Chargement du modèle ===
with open('./model.p', 'rb') as f:
    model_dict = pickle.load(f)

model = model_dict['model']

print("✅ Modèle chargé avec succès !")

# === Initialisation MediaPipe ===
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)
cap = cv2.VideoCapture(0)

while True:
    data_aux = []
    ret, frame = cap.read()
    if not ret:
        continue

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Dessiner la main détectée
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

        # Extraire les coordonnées (x, y)
        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                data_aux.extend([lm.x, lm.y])

        # Prédiction directe (le modèle renvoie déjà une lettre)
        try:
            prediction = model.predict([np.asarray(data_aux)])
            predicted_char = prediction[0]  # c’est déjà une lettre, pas un nombre

            print(f"✅ Lettre reconnue : {predicted_char}")
            cv2.putText(
                frame,
                f'{predicted_char}',
                (100, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3,
                cv2.LINE_AA
            )
        except Exception as e:
            print("⚠️ Erreur de prédiction :", e)
            cv2.putText(frame, "Erreur de prédiction", (100, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

    cv2.imshow("ASL Recognition", frame)

    # Appuyer sur ÉCHAP pour quitter
    if cv2.waitKey(5) & 0xFF == 27:
        print("👋 Fermeture du programme...")
        break

cap.release()
cv2.destroyAllWindows()
