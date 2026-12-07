"""Affiche les 3 catégories Rakuten les plus probables pour une image.

Usage : python tools/predict_image.py best_model.keras image.jpg
"""
import sys

import numpy as np
import tensorflow as tf
from tensorflow import keras

# Les 27 catégories, dans l'ordre des sorties du modèle (sortie 0 = code 10, etc.).
CATEGORIES = [
    (10, "Livres occasion"),
    (40, "Jeux vidéos, CDs, équipements, câbles, neufs"),
    (50, "Accessoires gaming"),
    (60, "Consoles de jeu"),
    (1140, "Figurines, objets pop culture"),
    (1160, "Cartes de jeux"),
    (1180, "Figurines et jeux de rôles"),
    (1280, "Jouets enfants"),
    (1281, "Jeux société enfants"),
    (1300, "Modélisme"),
    (1301, "Chaussettes bébés, petites photos"),
    (1302, "Jeux de plein air, habits"),
    (1320, "Puériculture, accessoires bébé"),
    (1560, "Mobilier général"),
    (1920, "Linge de maison, oreillers, coussins"),
    (1940, "Confiserie"),
    (2060, "Décoration"),
    (2220, "Animalerie"),
    (2280, "Journaux et revues occasion"),
    (2403, "Livres, BD et magazines"),
    (2462, "Jeux vidéos occasion"),
    (2522, "Fournitures papeterie et accessoires bureau"),
    (2582, "Mobilier de jardin"),
    (2583, "Piscine et accessoires"),
    (2585, "Outillage de jardin, équipements extérieurs"),
    (2705, "Livres neufs"),
    (2905, "Jeux vidéos pour PC"),
]

model_path, image_path = sys.argv[1], sys.argv[2]
model = keras.models.load_model(model_path, compile=False)

# Même prétraitement qu'à l'entraînement : 224 × 224 sans déformer, pixels dans [0, 255].
image = tf.io.decode_jpeg(tf.io.read_file(image_path), channels=3)
image = tf.image.resize_with_pad(image, 224, 224, antialias=True)
image = tf.cast(image, tf.float32)[None, ...]

# Le modèle renvoie 27 probabilités ; on garde les 3 plus grandes.
probabilities = model.predict(image, verbose=0)[0]
top3 = np.argsort(probabilities)[::-1][:3]

for rank, index in enumerate(top3, start=1):
    code, name = CATEGORIES[index]
    print(f"{rank}. {name} ({code}) : {probabilities[index]:.1%}")
