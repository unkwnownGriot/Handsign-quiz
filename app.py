from flask import Flask,render_template,request, jsonify
import pickle
import cv2
import mediapipe as mp
import numpy as np
import base64

app = Flask(__name__)

# loading the model 
model_dict = pickle.load(open("model.p","rb"))
model = model_dict["model"]


# mediapipe integration
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3)



# Loading the questions
import json
with open("questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

@app.route('/')
def index():
    return render_template('index.html',questions=questions)

@app.route("/get_questions")
def get_questions():
    return jsonify(questions)

@app.route("/detect_sign", methods=["POST"])
def detect_sign():
    data = request.json
    img_base64 = data.get("image")
    question_idx = data.get("question_idx")  # index de la question dans le JSON

    if img_base64 is None or question_idx is None:
        return jsonify({"error": "Missing image or question index"}), 400

    # Décodage image
    img_bytes = base64.b64decode(img_base64.split(",")[1])
    np_arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    # Mediapipe
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        data_aux = []
        for lm in hand_landmarks.landmark:
            data_aux.append(lm.x)
            data_aux.append(lm.y)
        try:
            predicted = model.predict([np.asarray(data_aux)])[0]
        except Exception as e:
            return jsonify({"error": str(e)}), 500

        # Récupérer la bonne réponse
        print("question_idx=",question_idx, "taille de questions=",len(questions))
        question = questions[question_idx]
        correct = question["answer"]
        is_correct = (predicted == correct)

        # Feedback simple
        feedback = "✅ Correct !" if is_correct else f"❌ Faux ! La bonne réponse était {correct}"

        return jsonify({
            "predicted": predicted,
            "correct": correct,
            "is_correct": is_correct,
            "feedback": feedback
        })
    else:
        return jsonify({
            "predicted": None,
            "correct": questions[question_idx]["answer"],
            "is_correct": False,
            "feedback": "⚠️ Aucune main détectée, réessaie..."
        })

if __name__ == "__main__":
    app.run(debug=True)
    
