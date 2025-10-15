import pygame
import cv2
import mediapipe as mp
import numpy as np
import pickle
import random
import time

# === Chargement du modèle ===
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# === Pygame setup ===
pygame.init()
info = pygame.display.Info()
WIDTH, HEIGHT = info.current_w, info.current_h  # Plein écran
win = pygame.display.set_mode((WIDTH, HEIGHT), pygame.FULLSCREEN)
clock = pygame.time.Clock()

# Couleurs
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 0, 0)
GREEN = (0, 180, 0)
BLUE = (0, 0, 255)

# Joueur
player = pygame.Rect(100, HEIGHT - 150, 80, 80)
jump = False
velocity_y = 0
gravity = 1

# Obstacle
obstacle = pygame.Rect(WIDTH, HEIGHT - 150, 80, 80)

# === Camera et Mediapipe ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)
cap = cv2.VideoCapture(0)

last_sign_time = 0
SIGN_COOLDOWN = 1.5  # éviter que le même signe soit lu plusieurs fois trop vite

# === Score ===
score = 0
high_score = 0


def detect_sign():
    """Capture une image de la caméra et prédit un signe (lettre)."""
    global last_sign_time
    if time.time() - last_sign_time < SIGN_COOLDOWN:
        return None

    ret, frame = cap.read()
    if not ret:
        return None

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    data_aux = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                data_aux.append(lm.x)
                data_aux.append(lm.y)

        prediction = model.predict([np.asarray(data_aux)])
        last_sign_time = time.time()
        return prediction[0]
    return None


# === Boucle principale ===
running = True
paused = False

while running:
    clock.tick(30)
    win.fill(WHITE)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        # Quitter avec ESC
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            running = False

    if not paused:
        # Gestion du saut (barre espace ou signe)
        keys = pygame.key.get_pressed()
        if (keys[pygame.K_SPACE] or detect_sign() == 'J') and not jump:
            jump = True
            velocity_y = -18  # impulsion vers le haut

        # Appliquer la gravité
        if jump:
            player.y += velocity_y
            velocity_y += gravity
            if player.y >= HEIGHT - 150:
                player.y = HEIGHT - 150
                jump = False

        # Mouvement obstacle
        obstacle.x -= 20
        if obstacle.x < -80:
            obstacle.x = WIDTH + random.randint(300, 800)
            score += 1  # ✅ Le joueur a évité un obstacle

        # Met à jour le meilleur score
        if score > high_score:
            high_score = score

        # Collision
        if player.colliderect(obstacle):
            paused = True
            print(f"💥 Collision ! Score: {score}")
    else:
        sign = detect_sign()
        if sign == 'Y':
            print("✅ Reprise du jeu !")
            paused = False
            obstacle.x = WIDTH
            player.y = HEIGHT - 150
            score = 0  # reset du score
        elif sign == 'N':
            print("👋 Fin du jeu.")
            running = False

    # === Dessiner le joueur et obstacle ===
    pygame.draw.rect(win, BLACK, player)
    pygame.draw.rect(win, RED, obstacle)

    # === Affichage du score ===
    font = pygame.font.SysFont("Arial", 36)
    score_text = font.render(f"Score: {score}", True, BLUE)
    high_score_text = font.render(f"High Score: {high_score}", True, GREEN)
    win.blit(score_text, (50, 50))
    win.blit(high_score_text, (50, 100))

    if paused:
        txt = font.render("💥 Collision ! Faites le signe Y pour rejouer ou N pour quitter.", True, (255, 0, 0))
        win.blit(txt, (WIDTH // 2 - txt.get_width() // 2, HEIGHT // 2 - 50))
    else:
        txt = font.render("Faites le signe 'J' pour sauter !", True, (0, 150, 0))
        win.blit(txt, (50, 150))

    pygame.display.flip()

# Fermer
cap.release()
pygame.quit()
