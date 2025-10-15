import cv2
import mediapipe as mp
import pygame
import sys
import math
import random

# === Initialisation MediaPipe ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# === Initialisation Pygame ===
pygame.init()
WIDTH, HEIGHT = 800, 400
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Finger Jump Runner 🖐️")
clock = pygame.time.Clock()

# === Joueur ===
player_size = 50
player_x = 100
player_y = HEIGHT - player_size - 50
velocity_y = 0
gravity = 1
jump_force = -18
is_jumping = False

# === Obstacles ===
obstacle_width = 40
obstacle_height = 60
obstacle_speed = 10
obstacles = []

# === Score ===
score = 0
font = pygame.font.Font(None, 36)

# === Couleurs ===
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (50, 150, 255)
RED = (255, 80, 80)
GROUND_Y = HEIGHT - 50

# === Webcam ===
cap = cv2.VideoCapture(0)

def detect_finger_touch(frame):
    """Détecte si le pouce et l'index se touchent."""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if not results.multi_hand_landmarks:
        return False

    hand_landmarks = results.multi_hand_landmarks[0]
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]

    # Calcul distance entre pouce et index
    distance = math.hypot(index_tip.x - thumb_tip.x, index_tip.y - thumb_tip.y)
    return distance < 0.05  # seuil de détection du "touch"

def spawn_obstacle():
    """Ajoute un obstacle aléatoire à droite de l’écran."""
    y = GROUND_Y - obstacle_height
    x = WIDTH + random.randint(100, 300)
    obstacles.append({
        "rect": pygame.Rect(x, y, obstacle_width, obstacle_height),
        "passed": False  # utilisé pour savoir si le joueur a dépassé l’obstacle
    })

def reset_game():
    """Réinitialise le jeu après une collision."""
    global obstacles, score, player_y, velocity_y, is_jumping
    obstacles.clear()
    score = 0
    player_y = HEIGHT - player_size - 50
    velocity_y = 0
    is_jumping = False

# === Boucle principale ===
spawn_timer = 0
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    touch_detected = detect_finger_touch(frame)

    # === Saut du joueur ===
    if touch_detected and not is_jumping:
        velocity_y = jump_force
        is_jumping = True

    player_y += velocity_y
    velocity_y += gravity

    if player_y >= GROUND_Y - player_size:
        player_y = GROUND_Y - player_size
        velocity_y = 0
        is_jumping = False

    # === Obstacles ===
    spawn_timer += 1
    if spawn_timer > 60:  # environ toutes les 2 secondes
        spawn_obstacle()
        spawn_timer = 0

    for obs in obstacles:
        obs["rect"].x -= obstacle_speed

        # Vérifie si le joueur a franchi l’obstacle
        if not obs["passed"] and obs["rect"].right < player_x:
            obs["passed"] = True
            score += 1

    # Supprimer obstacles hors écran
    obstacles = [obs for obs in obstacles if obs["rect"].x + obstacle_width > 0]

    # === Collision ===
    player_rect = pygame.Rect(player_x, player_y, player_size, player_size)
    for obs in obstacles:
        if player_rect.colliderect(obs["rect"]):
            screen.fill(WHITE)
            text = font.render(f"💀 GAME OVER! Score: {score}", True, RED)
            screen.blit(text, (WIDTH // 2 - 150, HEIGHT // 2))
            pygame.display.flip()
            pygame.time.wait(2000)
            reset_game()
            break

    # === Dessin du jeu ===
    screen.fill(WHITE)
    pygame.draw.rect(screen, BLACK, (0, GROUND_Y, WIDTH, 50))  # sol
    pygame.draw.rect(screen, BLUE, player_rect)  # joueur
    for obs in obstacles:
        pygame.draw.rect(screen, RED, obs["rect"])  # obstacles

    score_text = font.render(f"Score: {score}", True, BLACK)
    screen.blit(score_text, (10, 10))

    pygame.display.flip()

    # === Webcam ===
    # cv2.imshow("Webcam - Finger Jump", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC pour quitter
        break

    clock.tick(30)

cap.release()
cv2.destroyAllWindows()
pygame.quit()
sys.exit()
