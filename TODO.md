 ## Coses a fer

1)
 Error training KNN model: '<' not supported between instances of 'str' and 'int'

Intueixo que és perquè la Y és una label en text. Com m'ho faig per mantenir al model un diccionari amb les correspondencies de la Y i numeros?


Exacte, és això. La solució estàndard és LabelEncoder de sklearn:

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

# Abans d'entrenar
y_encoded = le.fit_transform(y)  # ["A00", "B01", "A00"] → [0, 1, 0]

# Entrenar amb y_encoded
knn.fit(X_train, y_encoded)

# Per recuperar les labels originals després de predir
y_pred_encoded = knn.predict(X_test)
y_pred_labels = le.inverse_transform(y_pred_encoded)  # [0, 1] → ["A00", "B01"]

# El "diccionari" de correspondències, si el vols consultar
correspondencies = dict(enumerate(le.classes_))
# → {0: "A00", 1: "B01", 2: "C03", ...}

Si vols guardar l'encoder per fer-lo servir més tard (per exemple en inferència):

import pickle

# Guardar
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

# Carregar
with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

Així sempre pots fer inverse_transform sobre les prediccions sense perdre la relació entre número i label original.

2)
L'embeddingsgemma ocupa una burrada. Potser seria més correcte fer servir Word2Vec (crec que hi ha una funció específica de Python que el fa)