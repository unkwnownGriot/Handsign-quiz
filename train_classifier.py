import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Charger les données
with open('./data.pickle', 'rb') as f:
    data_dict = pickle.load(f)

data = data_dict['data']
labels = data_dict['labels']

# 🧹 Vérifier que toutes les entrées ont la même longueur
lengths = [len(d) for d in data]
unique_lengths = set(lengths)

print(f"Tailles des échantillons détectées : {unique_lengths}")

# Si plusieurs tailles détectées, on garde uniquement la taille la plus fréquente
if len(unique_lengths) > 1:
    from collections import Counter
    most_common_length = Counter(lengths).most_common(1)[0][0]
    print(f"Nettoyage : on garde uniquement les échantillons de taille {most_common_length}")
    filtered_data = []
    filtered_labels = []

    for d, l in zip(data, labels):
        if len(d) == most_common_length:
            filtered_data.append(d)
            filtered_labels.append(l)

    data = np.asarray(filtered_data)
    labels = np.asarray(filtered_labels)
else:
    data = np.asarray(data)
    labels = np.asarray(labels)

print(f"Nombre d'échantillons après nettoyage : {len(data)}")

# Division train/test
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels
)

# Entraînement du modèle
model = RandomForestClassifier()
model.fit(x_train, y_train)

# Évaluation
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)
print(f'{score * 100:.2f}% des échantillons correctement classés !')

# Sauvegarde du modèle
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)
