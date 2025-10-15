import os
import cv2
import string

# Dossier principal
DATA_DIR = './data'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# 26 lettres majuscules (A-Z)
letters = list(string.ascii_uppercase)

# Nombre d'images à capturer par lettre
dataset_size = 500

cap = cv2.VideoCapture(0)

for letter in letters:
    # Crée un dossier pour chaque lettre
    letter_dir = os.path.join(DATA_DIR, letter)
    if not os.path.exists(letter_dir):
        os.makedirs(letter_dir)

    print(f'Collecte des données pour la lettre "{letter}"')

    # Attente avant de commencer
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.putText(frame, f'Lettre : {letter} - Appuyez sur "Q" pour commencer',
                    (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow('frame', frame)
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    # Capture des images
    counter = 0
    print(f'Début de la capture pour {letter}...')
    while counter < dataset_size:
        ret, frame = cap.read()
        if not ret:
            continue

        cv2.putText(frame, f'Lettre: {letter} ({counter+1}/{dataset_size})',
                    (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)
        cv2.imshow('frame', frame)

        # Quitter complètement avec Échap
        if cv2.waitKey(25) & 0xFF == 27:
            print("Capture interrompue par l'utilisateur.")
            cap.release()
            cv2.destroyAllWindows()
            exit()

        cv2.imwrite(os.path.join(letter_dir, f'{counter}.jpg'), frame)
        counter += 1

    print(f'✅ Capture terminée pour "{letter}"')

print("📸 Collecte de toutes les lettres terminée !")

cap.release()
cv2.destroyAllWindows()
