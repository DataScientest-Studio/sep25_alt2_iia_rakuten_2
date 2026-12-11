"""Génère les notebooks du parcours de classification supervisée des images.

Parcours : 00 données et splits → 01 CNN de zéro (baseline) → 02 transfer learning EfficientNetB0
→ 03 comparaison → 04 interprétabilité Grad-CAM. Les notebooks déjà exécutés ne sont pas écrasés,
sauf avec l'option --force.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "image_classification"


def source(text: str) -> list[str]:
    text = dedent(text).strip("\n") + "\n"
    return text.splitlines(keepends=True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source(text),
    }


def notebook(cells: list[dict], kernel_name: str = "python3", display_name: str = "Python 3") -> dict:
    for index, cell in enumerate(cells):
        cell["id"] = f"cell-{index:02d}"  # Identifiants stables : diffs Git lisibles.
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": display_name, "language": "python", "name": kernel_name},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


COMMON_CONFIG = r'''
from pathlib import Path
import json
import os
import random

import certifi
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

def find_project_root() -> Path:
    """Permet d'exécuter le notebook depuis sa racine ou son propre dossier."""
    candidates = [Path.cwd(), *Path.cwd().parents]
    for candidate in candidates:
        if (candidate / "data" / "raw_x.csv").exists() and (candidate / "images").exists():
            return candidate
    raise FileNotFoundError("Racine du projet introuvable (data/raw_x.csv et images/ attendus).")

ROOT = find_project_root()
DATA_DIR = ROOT / "data"
IMAGE_DIR = ROOT / "images" / "image_train"
ARTIFACTS_DIR = ROOT / "artifacts" / "image_classification"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("KERAS_HOME", str(ARTIFACTS_DIR / ".keras"))

print("Racine :", ROOT)
print("Artefacts :", ARTIFACTS_DIR)
print("Certificats SSL :", os.environ["SSL_CERT_FILE"])
'''


DATASET_FUNCTIONS = r'''
import tensorflow as tf

tf.keras.utils.set_random_seed(SEED)

TARGET_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

with open(ARTIFACTS_DIR / "class_mapping.json", encoding="utf-8") as handle:
    class_mapping = json.load(handle)

index_to_code = [int(value) for value in class_mapping["index_to_code"]]
code_to_index = {code: index for index, code in enumerate(index_to_code)}
NUM_CLASSES = len(index_to_code)

manifest = pd.read_csv(ARTIFACTS_DIR / "image_manifest.csv")
manifest["class_index"] = manifest["prdtypecode"].map(code_to_index)
assert manifest["class_index"].notna().all()

def decode_resize(path, label, weight):
    image = tf.io.read_file(path)
    image = tf.io.decode_jpeg(image, channels=3)
    image = tf.image.resize_with_pad(image, *TARGET_SIZE, antialias=True)
    image = tf.cast(image, tf.float32)  # Pixels dans [0, 255] : chaque modèle gère sa mise à l'échelle.
    return image, tf.cast(label, tf.int32), tf.cast(weight, tf.float32)

def make_dataset(frame, training=False, transform=None, weighted=False):
    paths = frame["image_path"].astype(str).to_numpy()
    labels = frame["class_index"].astype("int32").to_numpy()
    weights = frame["sample_weight"].astype("float32").to_numpy()
    ds = tf.data.Dataset.from_tensor_slices((paths, labels, weights))
    if training:
        ds = ds.shuffle(len(frame), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode_resize, num_parallel_calls=AUTOTUNE)
    if transform is not None:
        ds = ds.map(transform, num_parallel_calls=AUTOTUNE)
    if not weighted:
        ds = ds.map(lambda x, y, w: (x, y), num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds

train_df = manifest.query("split == 'train'").copy()
val_df = manifest.query("split == 'validation'").copy()
test_df = manifest.query("split == 'test'").copy()  # Réservé à l'évaluation finale (notebooks 03 et 04).
print(f"Train={len(train_df):,} | Validation={len(val_df):,} | Test={len(test_df):,} | Classes={NUM_CLASSES}")
'''


TRAINING_UTILS = r'''
import time

import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, f1_score, top_k_accuracy_score
from tensorflow import keras
from tensorflow.keras import layers

def build_augmentation():
    """Augmentation identique pour tous les modèles : seule l'architecture change d'un run à l'autre."""
    return keras.Sequential(
        [
            layers.RandomRotation(0.03, fill_mode="reflect", seed=SEED),
            layers.RandomZoom(0.10, fill_mode="reflect", seed=SEED),
            layers.RandomContrast(0.10, seed=SEED),
        ],
        name="augmentation",
    )

def compile_model(model, learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3_accuracy"),
        ],
    )

class EpochTimer(keras.callbacks.Callback):
    """Ajoute la durée de chaque époque au journal CSV."""

    def on_epoch_begin(self, epoch, logs=None):
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            logs["epoch_time_s"] = time.perf_counter() - self._start

def callbacks_for(run_dir, checkpoint_name, patience, append):
    run_dir.mkdir(parents=True, exist_ok=True)
    return [
        EpochTimer(),
        keras.callbacks.ModelCheckpoint(
            run_dir / checkpoint_name, monitor="val_loss", save_best_only=True
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7
        ),
        keras.callbacks.CSVLogger(run_dir / "training_log.csv", append=append),
    ]

def count_params(model):
    trainable = int(sum(np.prod(weight.shape) for weight in model.trainable_weights))
    return {"params_total": int(model.count_params()), "params_trainable": trainable}

def save_run_summary(run_dir, **values):
    """Fusionne les informations du run dans run_summary.json, relu par le notebook 03."""
    path = run_dir / "run_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    summary.update(values)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary

def evaluate_on_validation(model, dataset, frame):
    probabilities = model.predict(dataset, verbose=0)
    y_true = frame["class_index"].to_numpy()
    y_pred = probabilities.argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "top3_accuracy": float(top_k_accuracy_score(
            y_true, probabilities, k=3, labels=np.arange(NUM_CLASSES)
        )),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
    }
    return metrics, y_true, y_pred

def plot_history(log_path, title, phase_boundary=None):
    log = pd.read_csv(log_path)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(log["epoch"] + 1, log[metric], marker="o", label="train")
        ax.plot(log["epoch"] + 1, log[f"val_{metric}"], marker="o", label="validation")
        if phase_boundary is not None:
            ax.axvline(phase_boundary + 0.5, color="grey", linestyle="--", label="début du fine-tuning")
        ax.set_xlabel("Époque")
        ax.set_title(metric)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.6 / fig.get_figheight()))
    plt.show()
'''


CATEGORY_NAMES = r'''
category_names = {
    10: "Livres occasion",
    2280: "Journaux et revues occasion",
    2403: "Livres, BD et magazines",
    2522: "Fournitures papeterie et accessoires bureau",
    2705: "Livres neufs",
    40: "Jeux vidéos, CDs, équipements, câbles, neufs",
    50: "Accessoires gaming",
    60: "Consoles de jeu",
    2462: "Jeux vidéos occasion",
    2905: "Jeux vidéos pour PC",
    1140: "Figurines, objets pop culture",
    1160: "Cartes de jeux",
    1180: "Figurines et jeux de rôles",
    1280: "Jouets enfants",
    1281: "Jeux société enfants",
    1300: "Modélisme",
    1302: "Jeux de plein air, habits",
    1560: "Mobilier général",
    2582: "Mobilier de jardin",
    1320: "Puériculture, accessoires bébé",
    2220: "Animalerie",
    2583: "Piscine et accessoires",
    2585: "Outillage de jardin, équipements extérieurs",
    1920: "Linge de maison, oreillers, coussins",
    2060: "Décoration",
    1301: "Chaussettes bébés, petites photos",
    1940: "Confiserie",
}
missing_category_names = sorted(set(index_to_code) - set(category_names))
if missing_category_names:
    raise ValueError(f"Libellés manquants pour les catégories : {missing_category_names}")
readable_class_labels = [f"{code} — {category_names[code]}" for code in index_to_code]

def short_label(class_index):
    code = index_to_code[int(class_index)]
    return f"{code} {category_names[code]}"
'''


MODEL_LOADING = r'''
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

def load_evaluation_model(path):
    return keras.models.load_model(path, compile=False)

TRANSFER_DIR = ARTIFACTS_DIR / "efficientnet_transfer"

# Seuls les modèles des notebooks 01 et 02 sont évalués : ils ont été entraînés sur le split du notebook
# 00. Les modèles du premier parcours (archive_v1) ont vu une partie du jeu de test actuel à l'entraînement.
candidate_experiments = {
    "cnn_scratch": {
        "label": "1. CNN entraîné de zéro",
        "run_dir": ARTIFACTS_DIR / "cnn_scratch",
        "path": ARTIFACTS_DIR / "cnn_scratch" / "best_model.keras",
        "gradcam_layer": "features",
    },
    "efficientnet_frozen": {
        "label": "2. EfficientNetB0 gelé (feature extraction)",
        "run_dir": TRANSFER_DIR,
        "path": TRANSFER_DIR / "feature_extraction_best.keras",
        "gradcam_layer": "efficientnetb0",
    },
    "efficientnet_finetuned": {
        "label": "3. EfficientNetB0 fine-tuné",
        "run_dir": TRANSFER_DIR,
        "path": TRANSFER_DIR / "best_model.keras",
        "gradcam_layer": "efficientnetb0",
    },
}
experiments = {name: run for name, run in candidate_experiments.items() if run["path"].exists()}
for name, run in candidate_experiments.items():
    status = run["path"] if name in experiments else "absent"
    print(f"{run['label']:<45} {status}")

PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
PREDICTIONS_DIR.mkdir(exist_ok=True)
'''



notebooks: dict[str, dict] = {}


notebooks["00_preparer_donnees_et_splits.ipynb"] = notebook([
    md('''
    # 00. Préparer les données et les découpages

    Ce premier notebook construit le jeu de données de référence que tous les modèles image utilisent ensuite.
    Nous joignons d'abord les caractéristiques et les labels par `Id`, puis nous vérifions que chaque image
    existe et se lit correctement. Nous repérons ensuite les images uniformes et les doublons perceptuels, et
    nous contrôlons que ces doublons sont de vraies copies.

    Le découpage entraînement / validation / test est celui de la partie texte
    (`data/split_text_data_reduit.csv`). Nous en retirons les images dont une copie identique se trouve dans
    une autre partie, et nous excluons les groupes d'images associés à plusieurs labels, qu'aucun modèle ne
    peut apprendre. Le notebook s'achève par la sauvegarde d'un manifeste reproductible et du mapping des
    27 classes.

    Le calcul du pHash sur toutes les images est long la première fois. Son résultat est gardé en cache.
    '''),
    code(COMMON_CONFIG),
    md('''
    ## 1. Charger et joindre les tables

    Nous joignons les deux tables sur `Id` en vérifiant que la correspondance est bien une pour une. Un
    alignement par position pourrait décaler X et Y sans que personne ne s'en aperçoive.
    '''),
    code('''
    raw_x = pd.read_csv(DATA_DIR / "raw_x.csv")
    raw_y = pd.read_csv(DATA_DIR / "raw_y.csv")

    required_x = {"Id", "productid", "imageid"}
    required_y = {"Id", "prdtypecode"}
    assert required_x.issubset(raw_x.columns), required_x - set(raw_x.columns)
    assert required_y.issubset(raw_y.columns), required_y - set(raw_y.columns)
    assert raw_x["Id"].is_unique and raw_y["Id"].is_unique

    data = raw_x.merge(raw_y, on="Id", how="inner", validate="one_to_one")
    assert len(data) == len(raw_x) == len(raw_y)
    data["image_filename"] = (
        "image_" + data["imageid"].astype(str)
        + "_product_" + data["productid"].astype(str) + ".jpg"
    )
    data["image_path"] = data["image_filename"].map(lambda name: str((IMAGE_DIR / name).resolve()))
    data.head()
    '''),
    code('''
    exists = data["image_path"].map(os.path.isfile)
    print(f"Images trouvées : {exists.sum():,}/{len(data):,}")
    if not exists.all():
        display(data.loc[~exists, ["Id", "image_path"]].head())
        raise FileNotFoundError(f"{(~exists).sum()} images sont absentes.")

    counts = data["prdtypecode"].value_counts().sort_index()
    display(counts.rename("effectif").to_frame())
    print("Ratio classe majoritaire/minoritaire :", round(counts.max() / counts.min(), 2))
    '''),
    md('''
    ## 2. Qualité et empreinte perceptuelle

    Pour chaque image, nous calculons son empreinte perceptuelle (pHash) : deux images visuellement
    identiques ont la même. Les images sont lues une à une, sans jamais être toutes en mémoire en même temps.
    Nous considérons une image comme uniforme quand l'écart-type de ses niveaux de gris est inférieur à 5, la
    même valeur que dans notre analyse exploratoire.
    '''),
    code('''
    import hashlib
    from PIL import Image, UnidentifiedImageError
    import imagehash
    from tqdm.auto import tqdm

    HASH_CACHE = ARTIFACTS_DIR / "image_hashes.csv"

    def inspect_image(path):
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                gray = np.asarray(image.convert("L"), dtype=np.float32)
                return str(imagehash.phash(image)), float(gray.std()), True
        except (OSError, UnidentifiedImageError):
            return None, np.nan, False

    if HASH_CACHE.exists():
        image_info = pd.read_csv(HASH_CACHE)
        print("Cache chargé :", HASH_CACHE)
    else:
        rows = []
        for row in tqdm(data[["Id", "image_path"]].itertuples(index=False), total=len(data)):
            phash, gray_std, readable = inspect_image(row.image_path)
            rows.append({"Id": row.Id, "phash": phash, "gray_std": gray_std, "readable": readable})
        image_info = pd.DataFrame(rows)
        image_info.to_csv(HASH_CACHE, index=False)

    assert image_info["Id"].is_unique
    data = data.merge(image_info, on="Id", validate="one_to_one")
    data["uniform_image"] = data["gray_std"] < 5
    print(data[["readable", "uniform_image"]].value_counts())
    '''),
    md('''
    ## 3. Construire les groupes et contrôler les conflits

    Toutes les lignes qui partagent le même pHash reçoivent le même `duplicate_group`. Quand une même image
    apparaît sous plusieurs codes produit, le signal visuel se contredit : nous gardons le groupe dans le
    rapport d'audit, mais nous l'excluons de l'entraînement supervisé.
    '''),
    code('''
    data["duplicate_group"] = pd.factorize(data["phash"], sort=True)[0]
    group_stats = data.groupby("duplicate_group").agg(
        group_size=("Id", "size"),
        label_count=("prdtypecode", "nunique"),
    )
    data = data.join(group_stats, on="duplicate_group")
    data["label_conflict"] = data["label_count"] > 1
    data["eligible"] = data["readable"] & ~data["uniform_image"] & ~data["label_conflict"]

    audit = pd.Series({
        "lignes_total": len(data),
        "images_illisibles": (~data["readable"]).sum(),
        "images_uniformes": data["uniform_image"].sum(),
        "lignes_dans_groupes_dupliques": (data["group_size"] > 1).sum(),
        "groupes_avec_labels_contradictoires": group_stats["label_count"].gt(1).sum(),
        "lignes_eligibles": data["eligible"].sum(),
    })
    display(audit.to_frame("valeur"))
    '''),
    md('''
    ### Contrôle de la fiabilité du pHash

    Le pHash résume une image en 64 bits à partir de ses basses fréquences. Deux images de même empreinte ne
    sont donc pas forcément identiques. Pour le vérifier, nous comparons chaque image d'un groupe à la
    première du groupe, avec l'écart moyen des niveaux de gris sur des vignettes de 128 × 128 pixels. Cet
    écart ne porte que sur les pixels qui ne sont pas du fond blanc : sinon, deux petits objets différents
    posés sur un grand fond blanc paraîtraient identiques.

    Un groupe est une vraie copie si cet écart reste sous 10 niveaux de gris (sur 255) pour tous ses membres.
    Ce seuil absorbe les différences de compression et de redimensionnement, mais pas un objet différent. Ce
    contrôle ne modifie pas les groupes : il mesure seulement leur fiabilité.
    '''),
    code('''
    def thumbnail(path):
        with Image.open(path) as image:
            return np.asarray(image.convert("L").resize((128, 128)), dtype=np.float32)

    def foreground_gap(first, other):
        foreground = (first < 235) | (other < 235)
        return float(np.abs(first - other)[foreground].mean()) if foreground.any() else 0.0

    max_gap = {}
    for group, paths in data.loc[data["group_size"] > 1].groupby("duplicate_group")["image_path"]:
        reference = thumbnail(paths.iloc[0])
        max_gap[group] = max(foreground_gap(reference, thumbnail(path)) for path in paths.iloc[1:])

    group_check = group_stats.loc[list(max_gap)].assign(max_gap=pd.Series(max_gap))
    group_check["vraies_copies"] = group_check["max_gap"] < 10
    false_groups = group_check.index[~group_check["vraies_copies"]]
    data["true_copy_group"] = ~data["duplicate_group"].isin(false_groups)

    size_band = pd.cut(group_check["group_size"], [1, 2, 3, 5, 10, np.inf], labels=["2", "3", "4-5", "6-10", "> 10"])
    copy_table = group_check.groupby([size_band, group_check["label_count"] > 1], observed=True).agg(
        groupes=("group_size", "size"),
        lignes=("group_size", "sum"),
        part_vraies_copies=("vraies_copies", "mean"),
    )
    copy_table.index = copy_table.index.set_names(["taille du groupe", "labels contradictoires"])
    display(copy_table.style.format({"part_vraies_copies": "{:.0%}"}))

    biggest = group_check.sort_values("group_size").iloc[-1]
    print(f"Plus gros groupe : {biggest['group_size']} images, {biggest['label_count']} catégories, "
          f"vraie copie : {biggest['vraies_copies']}")
    print(f"Lignes exclues pour conflit qui ne sont pas de vraies copies : "
          f"{(data['label_conflict'] & ~data['true_copy_group']).sum():,} / {data['label_conflict'].sum():,}")
    '''),
    md('''
    ### Lecture de l'audit

    Les 84 916 images existent et sont toutes lisibles. Seules 50 sont uniformes, vides ou presque : elles ne
    portent aucune information visuelle, nous les écartons.

    Les doublons sont plus nombreux : 11 517 lignes (13,6 %) appartiennent à l'un des 3 927 groupes de même
    pHash. Si nous les laissions tels quels, une image présente en dix exemplaires pèserait dix fois dans la
    perte, et ses copies pourraient se retrouver à la fois en entraînement et en évaluation (voir la
    section 4).

    Le contrôle de pixels montre que le pHash est fiable surtout quand les labels s'accordent. Les groupes
    sans conflit de labels sont à 92–96 % de vraies copies. Les groupes en conflit sont en revanche souvent de
    faux doublons, et au-delà de 5 images aucun n'est une vraie copie : le plus gros réunit 73 produits
    différents, répartis sur 18 catégories. Ce sont de petits objets posés au centre d'un grand fond blanc.
    Le fond domine les basses fréquences, et des images différentes reçoivent la même empreinte.

    Parmi les 2 513 lignes exclues pour conflit, 1 379 sont donc des images distinctes que nous écartons à
    tort (1,6 % des données). L'effet sur les modèles reste faible. Pour récupérer ces images, il faudrait
    confirmer chaque groupe par ce contrôle de pixels avant de l'exclure. Au total, 82 375 lignes (97 %) sont
    éligibles.
    '''),
    md('''
    ## 4. Split : reprise du découpage de la partie texte

    Nous reprenons le découpage de la modélisation texte (`data/split_text_data_reduit.csv`, une ligne par
    `imageid`). Ainsi, les modèles texte, image et leur fusion sont entraînés et évalués sur les mêmes
    produits. Sans cela, la fusion verrait en test des produits que l'un des deux modèles a déjà appris.

    Environ 80 % des images vont à l'entraînement, où le modèle apprend ses poids. 10 % vont à la validation,
    qui nous sert à piloter l'entraînement (meilleure époque, arrêt anticipé, baisse du taux d'apprentissage)
    et à comparer les variantes. Les 10 % restants forment le test, que nous n'utilisons qu'une seule fois, à
    la fin (notebooks 03 et 04), pour mesurer les performances finales. La validation sert à prendre des
    décisions : un score mesuré dessus est donc légèrement optimiste. Le test n'intervient dans aucune
    décision, et c'est lui qui donne l'estimation des performances sur de nouveaux produits.

    Nous ne gardons que les images éligibles (section 3). Celles que le fichier ne contient pas n'ont pas de
    partie attribuée : nous les écartons plutôt que de créer des produits propres à la partie image.

    Le découpage texte ne tient pas compte des groupes de doublons d'images. Une image de validation ou de
    test peut donc avoir une copie identique (même pHash) dans une autre partie. Si cette copie est dans
    l'entraînement, le modèle l'a déjà vue avec la même catégorie, ce qui gonflerait son score. Nous retirons
    ces images de la validation et du test lorsque leur copie est dans l'entraînement. Nous retirons aussi de
    la validation celles dont la copie est dans le test, pour que le test, qui donne la mesure finale, reste
    aussi complet que possible.

    Nous ne les déplaçons pas vers l'entraînement : le modèle image apprendrait alors des produits que la
    partie texte garde en validation ou en test, ce qui fausserait la fusion. Rien n'est perdu pour
    l'apprentissage, puisque leur copie identique est déjà dans l'entraînement. Après ce retrait, aucun
    groupe de doublons n'est partagé entre deux parties.

    Enfin, le `sample_weight` est l'inverse de la taille du groupe : dix copies d'une même image ne pèseront
    pas dix fois plus qu'une image unique. Nous renormalisons ces poids autour de 1 sur l'entraînement, pour
    que l'échelle de la loss reste stable.
    '''),
    code('''
    SPLIT_FILE = DATA_DIR / "split_text_data_reduit.csv"
    reference_split = pd.read_csv(SPLIT_FILE)
    assert {"imageid", "prdtypecode", "split"}.issubset(reference_split.columns)
    assert reference_split["imageid"].is_unique
    reference_split["split"] = reference_split["split"].replace({"val": "validation"})
    assert set(reference_split["split"]) == {"train", "validation", "test"}

    eligible = data.loc[data["eligible"]]
    model_data = eligible.merge(
        reference_split[["imageid", "prdtypecode", "split"]].rename(columns={"prdtypecode": "reference_code"}),
        on="imageid", how="inner", validate="one_to_one",
    ).reset_index(drop=True)
    assert (model_data["prdtypecode"] == model_data["reference_code"]).all(), "labels différents du fichier"
    model_data = model_data.drop(columns="reference_code")
    assert (model_data.groupby("split")["prdtypecode"].nunique() == model_data["prdtypecode"].nunique()).all()

    print(f"Images éligibles absentes du fichier (écartées) : {(~eligible['imageid'].isin(reference_split['imageid'])).sum():,}")
    print(f"Images du fichier non éligibles (écartées)      : {(~reference_split['imageid'].isin(eligible['imageid'])).sum():,}")

    # On retire de la validation et du test les images dont une copie identique (même pHash) est dans une autre partie.
    def groups_of(split):
        return set(model_data.loc[model_data["split"] == split, "duplicate_group"])

    in_train = model_data["duplicate_group"].isin(groups_of("train"))
    in_test = model_data["duplicate_group"].isin(groups_of("test"))
    is_validation = model_data["split"] == "validation"
    removed = ((model_data["split"] != "train") & in_train) | (is_validation & ~in_train & in_test)
    removal_table = pd.DataFrame({
        "avant": model_data["split"].value_counts(),
        "copie en train": model_data.loc[in_train & (model_data["split"] != "train"), "split"].value_counts(),
        "copie en test": model_data.loc[is_validation & ~in_train & in_test, "split"].value_counts(),
    }).reindex(["train", "validation", "test"]).fillna(0).astype(int)
    removed_true_copies = model_data.loc[removed, "true_copy_group"].mean()
    model_data = model_data.loc[~removed].reset_index(drop=True)
    removal_table["après"] = model_data["split"].value_counts()
    display(removal_table)
    print(f"Images retirées appartenant à un groupe de vraies copies (section 3) : {removed_true_copies:.1%}")

    # Contrôles : plus aucun groupe de doublons partagé entre deux parties, et les 27 classes dans chacune.
    for first, second in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert not groups_of(first) & groups_of(second), (first, second)
    assert (model_data.groupby("split")["prdtypecode"].nunique() == model_data["prdtypecode"].nunique()).all()

    model_data["sample_weight"] = 1.0 / model_data["group_size"]
    train_mean = model_data.loc[model_data["split"] == "train", "sample_weight"].mean()
    model_data["sample_weight"] /= train_mean

    split_table = pd.crosstab(model_data["prdtypecode"], model_data["split"])[["train", "validation", "test"]]
    for column in ["validation", "test"]:
        split_table[f"{column}_pct"] = 100 * split_table[column] / split_table[["train", "validation", "test"]].sum(axis=1)
    display(split_table.style.format({"validation_pct": "{:.1f}", "test_pct": "{:.1f}"}))
    print(model_data["split"].value_counts(normalize=True).round(3).to_dict())
    '''),
    md('''
    ### Lecture du découpage

    80 992 images éligibles figurent dans le fichier de la partie texte. Nous écartons les 1 383 images
    éligibles que le fichier ne contient pas, ainsi que les 2 511 images du fichier qui ne sont pas éligibles
    (surtout les conflits de la section 3).

    Le retrait des copies touche 770 images de validation (9,5 %) et 744 images de test (9,2 %), dont la copie
    se trouvait dans une autre partie, presque toujours l'entraînement. Près d'une image d'évaluation sur dix
    aurait donc été déjà vue par le modèle : sans ce retrait, le score de test aurait été gonflé. 95 % des
    images retirées appartiennent à des groupes de vraies copies (section 3). Les autres sont de faux
    doublons, retirés par excès de prudence : le test est un peu plus petit, mais la mesure n'est pas faussée.

    La catégorie 2583 (piscine) est la plus touchée : sa part de test tombe à 6,8 % au lieu des 10 % visés. Le
    même visuel y revient pour de nombreux produits, et beaucoup d'images d'évaluation avaient une copie en
    entraînement. Les autres catégories restent entre 7,8 et 10,1 %.

    La répartition finale est de 64 786 / 7 344 / 7 348 images (81,5 / 9,2 / 9,2 %), avec les 27 catégories
    présentes dans chaque partie. Les petites catégories demandent de la prudence : 1301 n'a que 49 images de
    test, 60 en a 70 et 1180, 73. Une image y pèse 1,4 à 2 points de rappel, donc leur F1 de test est à lire
    avec précaution.
    '''),
    md('''
    ## 5. Sauvegarder le manifeste

    Les codes métier ne sont pas forcément contigus. Le mapping les transforme en indices de `0` à `26` pour
    la couche softmax, et permet de revenir ensuite au `prdtypecode` d'origine.
    '''),
    code('''
    columns = [
        "Id", "productid", "imageid", "image_path", "prdtypecode", "phash",
        "duplicate_group", "group_size", "sample_weight", "split",
    ]
    manifest = model_data[columns].copy()
    manifest.to_csv(ARTIFACTS_DIR / "image_manifest.csv", index=False)

    index_to_code = sorted(int(code) for code in manifest["prdtypecode"].unique())
    mapping = {"index_to_code": index_to_code}
    with open(ARTIFACTS_DIR / "class_mapping.json", "w", encoding="utf-8") as handle:
        json.dump(mapping, handle, indent=2, ensure_ascii=False)

    split_table.to_csv(ARTIFACTS_DIR / "split_summary.csv")
    data.to_csv(ARTIFACTS_DIR / "image_quality_audit.csv", index=False)
    print("Manifeste :", ARTIFACTS_DIR / "image_manifest.csv")
    print("Mapping   :", ARTIFACTS_DIR / "class_mapping.json")
    '''),
])


notebooks["01_cnn_from_scratch.ipynb"] = notebook([
    md('''
    # 01. Baseline : CNN entraîné de zéro

    Ce notebook pose le point de référence du parcours image : un réseau convolutif simple, initialisé
    aléatoirement, qui n'apprend qu'à partir des images Rakuten. Son score, bon ou mauvais, mesure ce que les
    données permettent d'apprendre sans aucune connaissance préalable.

    Le protocole est exactement le même que pour le notebook 02 (transfer learning). Nous reprenons le même
    manifeste, le même découpage groupé et les mêmes poids d'échantillon (notebook 00), la même résolution de
    224 × 224, la même augmentation, la même perte et les mêmes callbacks. La tête de classification est
    identique elle aussi : pooling global, dropout de 0,30 et softmax à 27 classes.

    Seuls l'architecture du corps convolutif et son initialisation changent. L'écart mesuré dans le
    notebook 03 sera donc attribuable au transfert de connaissances d'ImageNet.
    '''),
    code(COMMON_CONFIG),
    code(DATASET_FUNCTIONS),
    code(TRAINING_UTILS),
    md('''
    ## Architecture

    Le corps convolutif empile cinq blocs `Conv 3×3 → BatchNorm → ReLU` :

    | Bloc | Filtres | Sortie | Rôle |
    | --- | --- | --- | --- |
    | 1 | 32 (stride 2) + max pooling | 56 × 56 | réduit vite la résolution pour limiter le coût |
    | 2 | 64 + max pooling | 28 × 28 | motifs simples : bords, textures |
    | 3 | 128 + max pooling | 14 × 14 | motifs composés |
    | 4 | 256 | 14 × 14 | parties d'objets |
    | 5 | 256 | 14 × 14 | dernière couche convolutive, utilisée par Grad-CAM |

    La couche `Rescaling(1/255)` est intégrée au modèle. Le pipeline fournit des pixels dans `[0, 255]`, comme
    pour EfficientNet, et chaque modèle gère sa propre mise à l'échelle. Nous avons ajouté la BatchNorm pour
    stabiliser l'apprentissage depuis une initialisation aléatoire.

    Le corps est regroupé dans un sous-modèle nommé `features`. Sa sortie de 14 × 14 × 256 sert de support
    aux cartes Grad-CAM du notebook 04. Le réseau compte environ 1 million de paramètres, tous entraînables,
    contre environ 4 millions (pré-entraînés) pour EfficientNetB0.
    '''),
    code('''
    def conv_block(x, filters, name, strides=1, pool=True):
        x = layers.Conv2D(filters, 3, strides=strides, padding="same", use_bias=False, name=f"{name}_conv")(x)
        x = layers.BatchNormalization(name=f"{name}_bn")(x)
        x = layers.Activation("relu", name=f"{name}_relu")(x)
        if pool:
            x = layers.MaxPooling2D(name=f"{name}_pool")(x)
        return x

    def build_cnn_scratch():
        image = keras.Input(shape=(*TARGET_SIZE, 3), name="pixels")
        x = layers.Rescaling(1.0 / 255, name="rescaling")(image)
        x = conv_block(x, 32, "block1", strides=2)
        x = conv_block(x, 64, "block2")
        x = conv_block(x, 128, "block3")
        x = conv_block(x, 256, "block4", pool=False)
        x = conv_block(x, 256, "block5", pool=False)
        features = keras.Model(image, x, name="features")

        inputs = keras.Input(shape=(*TARGET_SIZE, 3), name="image")
        x = build_augmentation()(inputs)
        x = features(x)
        x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
        x = layers.Dropout(0.30, seed=SEED)(x)
        outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="prdtypecode")(x)
        return keras.Model(inputs, outputs, name="cnn_scratch")
    '''),
    code('''
    RUN_NAME = "cnn_scratch"
    RUN_DIR = ARTIFACTS_DIR / RUN_NAME
    train_ds = make_dataset(train_df, training=True, weighted=True)
    val_ds = make_dataset(val_df, training=False, weighted=False)

    model = build_cnn_scratch()
    compile_model(model, learning_rate=1e-3)
    model.get_layer("features").summary()
    model.summary()
    params = count_params(model)
    print(params)
    '''),
    md('''
    ### Schéma de l'architecture

    Le schéma est dessiné à partir de `model` lui-même (formes de sortie, nombre de paramètres, attribut
    `trainable` de chaque couche) : il reste donc juste si l'architecture change.

    Chaque volume orange est la sortie d'un bloc convolutif. Sa hauteur suit la résolution (de 224 à 14
    pixels) et son épaisseur le nombre de filtres (de 32 à 256). L'image rétrécit en gagnant en profondeur :
    le réseau échange la précision de position contre des descripteurs plus riches. Les cadres en pointillés
    sont des opérations sans poids, où rien n'est appris.

    La flèche rouge suit la rétropropagation. Le réseau part de poids aléatoires : l'erreur remonte jusqu'au
    bloc 1 et tous les poids sont ajustés. C'est la différence essentielle avec le notebook 02, où la plus
    grande partie du réseau est gelée.
    '''),
    code('''
    import sys

    # Les fonctions de dessin vivent à côté des notebooks, dans architecture_diagrams.py.
    sys.path.insert(0, str(ROOT / "notebooks" / "image_classification"))
    from architecture_diagrams import draw_cnn_architecture

    draw_cnn_architecture(model)
    '''),
    md('''
    ## Entraînement

    Nous utilisons Adam avec un taux d'apprentissage de 1e-3, valeur classique pour un réseau initialisé
    aléatoirement. L'entraînement dure jusqu'à 30 époques : partant de zéro, le réseau converge plus
    lentement qu'une tête posée sur des représentations déjà apprises. L'arrêt anticipé (patience 5) coupe
    l'entraînement dès que la perte de validation ne progresse plus, et le meilleur modèle selon `val_loss`
    est sauvegardé dans `cnn_scratch/best_model.keras`.
    '''),
    code('''
    EPOCHS = 30
    start = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        verbose=2,
        callbacks=callbacks_for(RUN_DIR, "best_model.keras", patience=5, append=False),
    )
    train_time_min = (time.perf_counter() - start) / 60
    model.save(RUN_DIR / "final_model.keras")
    print(f"Durée d'entraînement : {train_time_min:.1f} min")
    '''),
    md('''
    ## Courbes d'apprentissage

    Un écart entre les courbes d'entraînement et de validation signale un éventuel surapprentissage. À
    l'inverse, un plateau précoce de la validation indique une capacité limitée du modèle.
    '''),
    code('''
    plot_history(RUN_DIR / "training_log.csv", "CNN entraîné de zéro")
    '''),
    md('''
    ### Analyse des courbes

    Le journal `training_log.csv` enregistre aussi le taux d'apprentissage de chaque époque, ce qui explique
    l'essentiel de la forme des courbes.

    Au début, de l'époque 1 à 5, l'entraînement est instable. Il progresse pourtant régulièrement : l'accuracy
    passe de 0,26 à 0,45 et la perte de 2,58 à 1,90. La validation monte jusqu'à 0,35 à l'époque 3, puis
    rechute à 0,26–0,28, avec une perte qui remonte de 2,21 à 2,53. L'entraînement ne diverge pas, c'est
    l'évaluation qui décroche. Nous y voyons deux causes probables, liées au taux de 1e-3, élevé pour ce
    réseau. Les poids bougent beaucoup à chaque lot, et l'état mesuré en fin d'époque est donc bruité. De
    plus, en évaluation, les couches BatchNorm utilisent des moyennes mobiles calculées sur les lots
    précédents, en retard sur des poids qui changent vite.

    À l'époque 6, la validation fait un saut. La perte de validation ne s'améliorant plus depuis deux
    époques, `ReduceLROnPlateau` divise le taux par 5 (1e-3 → 2e-4). Dès l'époque suivante, l'accuracy de
    validation passe de 0,28 à 0,49 et sa perte de 2,53 à 1,73. Les courbes de validation suivent ensuite
    celles de l'entraînement.

    À partir de l'époque 10, un plateau s'installe. Le taux est encore réduit cinq fois, jusqu'à 1e-7, et
    chaque baisse n'apporte plus que quelques dixièmes de point. La meilleure perte de validation (1,628) est
    atteinte à l'époque 21. L'arrêt anticipé coupe à l'époque 26, après cinq époques sans amélioration, et
    restaure ce meilleur état. Il économise 4 époques, soit environ 15 minutes.

    Le surapprentissage reste faible, mais la capacité du modèle est limitée. En fin d'entraînement, l'accuracy
    vaut 0,537 en entraînement et 0,513 en validation, et la perte 1,57 et 1,63. Les métriques d'entraînement
    sont mesurées avec l'augmentation et le dropout actifs, ce qui les sous-estime un peu : l'écart réel est
    donc un peu plus grand, mais il reste modéré. Le modèle ne mémorise pas les images d'entraînement, il
    plafonne sur les deux jeux à la fois. Il lui manque de la capacité ou de meilleures représentations, et
    prolonger l'entraînement n'apporterait rien. C'est la piste que teste le notebook 02, avec des
    représentations pré-entraînées.
    '''),
    md('''
    ## Évaluation rapide sur la validation

    Nous rechargeons les poids du meilleur checkpoint (`best_model.keras`) avant d'évaluer. Ce score sert à
    suivre l'entraînement. Il est légèrement optimiste, puisque la validation a choisi ce checkpoint. Le jeu
    de test n'est pas utilisé ici : le notebook 03 l'évalue une seule fois, pour tous les modèles.
    '''),
    code('''
    model.load_weights(RUN_DIR / "best_model.keras")
    metrics, y_true, y_pred = evaluate_on_validation(model, val_ds, val_df)
    display(pd.Series(metrics).to_frame("validation").style.format("{:.4f}"))
    print(classification_report(y_true, y_pred, target_names=[str(code) for code in index_to_code]))

    save_run_summary(
        RUN_DIR,
        label="CNN entraîné de zéro",
        epochs_run=len(history.history["loss"]),
        train_time_min=round(train_time_min, 1),
        **params,
        validation=metrics,
    )
    '''),
    md('''
    ### Analyse de l'évaluation

    Le meilleur checkpoint (époque 21) obtient 0,512 d'accuracy et 0,733 de top 3 en validation, pour un F1
    pondéré de 0,487 et un F1 macro de 0,422.

    Les petites catégories sont mal apprises. L'écart de 0,06 entre F1 pondéré et F1 macro le signale, et le
    rapport par classe le confirme. Trois catégories ne sont presque jamais retrouvées (rappel de 4 % au
    plus) : 1180 figurines et jeux de rôle, 1301 et 2220 animalerie. Cinq autres restent à 15 % ou moins : 50,
    1281, 1302, 2582 et 2585. Le `sample_weight` compense les copies, pas le déséquilibre entre catégories, et
    le modèle reste attiré par les grandes. La catégorie 2060 (décoration), par exemple, est prédite trop
    souvent : sa précision n'est que de 0,33.

    La taille n'explique pas tout. La catégorie 2905 (jeux PC), aussi rare que 1180 ou 2220, atteint 0,92 de
    rappel, car ses images sont très standardisées (boîtier de jeu vu de face). Les catégories manquées sont à
    la fois rares et visuellement hétérogènes, ou proches d'une autre catégorie : 2582 mobilier de jardin et
    1560 mobilier, 1281 jeux de société et 1280 jouets. À l'inverse, les meilleures catégories ont un visuel
    standardisé : cartes de jeux (1160, F1 0,87), livres neufs (2705, 0,79), journaux et jeux PC (2280 et
    2905, 0,73).

    Ces scores servent de repère pour le notebook 02. Ils sont mesurés sur la validation, qui a servi à
    choisir le checkpoint, et ne remplacent donc pas l'évaluation finale sur le test (notebook 03).
    '''),
], kernel_name="rakuten-metal", display_name="Rakuten TensorFlow Metal")


notebooks["02_transfer_learning_efficientnet.ipynb"] = notebook([
    md('''
    # 02. Amélioration : transfer learning avec EfficientNetB0

    Ce notebook cherche à améliorer la baseline du notebook 01 en réutilisant un réseau pré-entraîné sur
    ImageNet (1,3 million d'images, 1 000 classes). Ses couches ont déjà appris des contours, des textures et
    des formes génériques, il reste à les adapter aux 27 catégories Rakuten.

    L'entraînement se fait en deux étapes, chacune sauvegardée et évaluée séparément. La première est la
    feature extraction : le backbone est gelé et seule la nouvelle tête apprend
    (`feature_extraction_best.keras`). La seconde est le fine-tuning : nous dégelons les 30 dernières couches
    du backbone et nous les ajustons avec un taux d'apprentissage très faible (`best_model.keras`).

    Le protocole (données, découpage, augmentation, perte, callbacks) est le même que pour le notebook 01.
    EfficientNet Keras intègre sa propre mise à l'échelle et attend des pixels dans `[0, 255]`.
    '''),
    code(COMMON_CONFIG),
    code(DATASET_FUNCTIONS),
    code(TRAINING_UTILS),
    md('''
    ## Architecture

    Le backbone est EfficientNetB0 sans sa tête ImageNet (`include_top=False`), soit environ 4 millions de
    paramètres. Sa sortie est une carte 7 × 7 × 1280. La tête est identique à celle du CNN du notebook 01 :
    pooling global, dropout de 0,30 et softmax à 27 classes.

    Nous appelons le backbone avec `training=False`. Ses couches BatchNorm restent ainsi en mode inférence,
    même une fois dégelées, pour ne pas dégrader leurs statistiques ImageNet avec des lots de 32 images.
    '''),
    code('''
    def build_efficientnet():
        inputs = keras.Input(shape=(*TARGET_SIZE, 3), name="image")
        x = build_augmentation()(inputs)
        local_weights = ARTIFACTS_DIR / ".keras" / "models" / "efficientnetb0_notop.h5"
        weights = str(local_weights) if local_weights.exists() else "imagenet"
        print("Poids EfficientNet :", weights)
        backbone = keras.applications.EfficientNetB0(
            include_top=False,
            weights=weights,
            input_shape=(*TARGET_SIZE, 3),
        )
        backbone.trainable = False
        x = backbone(x, training=False)
        x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
        x = layers.Dropout(0.30, seed=SEED)(x)
        outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="prdtypecode")(x)
        return keras.Model(inputs, outputs, name="efficientnet_transfer"), backbone

    def unfreeze_last_layers(backbone, count=30):
        backbone.trainable = True
        for layer in backbone.layers[:-count]:
            layer.trainable = False
        # Les statistiques de BatchNorm restent figées sur ce dataset relativement petit.
        for layer in backbone.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
    '''),
    code('''
    RUN_NAME = "efficientnet_transfer"
    RUN_DIR = ARTIFACTS_DIR / RUN_NAME
    train_ds = make_dataset(train_df, training=True, weighted=True)
    val_ds = make_dataset(val_df, training=False, weighted=False)

    model, backbone = build_efficientnet()
    compile_model(model, learning_rate=1e-3)
    model.summary()
    params_frozen = count_params(model)
    print(params_frozen)
    '''),
    md('''
    ### Schéma : ce qui est gelé à l'étape 1

    Chaque bande verticale du backbone représente l'une de ses 237 couches, regroupées par étage (stem, blocs
    1 à 7, top). La couleur est lue sur le modèle, couche par couche. Le bleu désigne une couche à poids
    gelée, dont les poids ImageNet ne changent pas. Le gris désigne une couche sans poids (activation,
    addition, pooling…), où il n'y a rien à geler ni à apprendre. L'orange désigne les poids appris pendant
    l'entraînement : à cette étape, seule la couche `Dense` de la tête.

    Geler une couche ne la désactive pas : chaque image traverse tout le backbone (propagation avant). Seule
    la mise à jour des poids s'arrête à la tête, comme le montre la flèche rouge. `snapshot_frozen` conserve
    cet état pour le comparer à celui de l'étape 2.
    '''),
    code('''
    import sys

    # Les fonctions de dessin vivent à côté des notebooks, dans architecture_diagrams.py.
    sys.path.insert(0, str(ROOT / "notebooks" / "image_classification"))
    from architecture_diagrams import draw_transfer_steps, draw_unfrozen_zoom, snapshot_backbone

    # Le taux d'apprentissage affiché est lu dans l'optimiseur compilé.
    snapshot_frozen = snapshot_backbone(model, backbone, "Étape 1 — feature extraction")
    draw_transfer_steps(snapshot_frozen)
    '''),
    md('''
    ## Étape 1 : feature extraction (backbone gelé)

    Seule la tête apprend, soit environ 35 000 paramètres. Elle est initialisée aléatoirement : si le backbone
    était libre dès le départ, ses premiers gradients, importants, détruiraient les représentations ImageNet.
    Un taux d'apprentissage de 1e-3 convient, puisque seuls des poids neufs sont ajustés.
    '''),
    code('''
    EPOCHS_FROZEN = 8
    start = time.perf_counter()
    history_frozen = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FROZEN,
        verbose=2,
        callbacks=callbacks_for(RUN_DIR, "feature_extraction_best.keras", patience=4, append=False),
    )
    time_frozen_min = (time.perf_counter() - start) / 60

    # Le fine-tuning repart du meilleur état de l'étape 1, qui est aussi celui évalué ici.
    model.load_weights(RUN_DIR / "feature_extraction_best.keras")
    metrics_frozen, _, _ = evaluate_on_validation(model, val_ds, val_df)
    display(pd.Series(metrics_frozen).to_frame("feature extraction").style.format("{:.4f}"))
    save_run_summary(
        RUN_DIR,
        label="EfficientNetB0 transfer learning",
        feature_extraction={
            "epochs_run": len(history_frozen.history["loss"]),
            "train_time_min": round(time_frozen_min, 1),
            **params_frozen,
            "validation": metrics_frozen,
        },
    )
    '''),
    md('''
    ## Étape 2 : fine-tuning des 30 dernières couches

    Nous dégelons les 30 dernières couches du backbone, les plus profondes. Elles encodent des motifs
    spécifiques à ImageNet, qu'il est utile d'adapter aux produits Rakuten. Les premières couches, qui
    détectent des motifs génériques (bords, textures), restent gelées, et la BatchNorm aussi, pour la raison
    donnée plus haut.

    Le taux d'apprentissage est de 1e-5, soit cent fois moins qu'à l'étape 1. Un pas trop grand effacerait
    les représentations pré-entraînées (oubli catastrophique).
    '''),
    code('''
    unfreeze_last_layers(backbone, count=30)
    compile_model(model, learning_rate=1e-5)

    unfrozen = [layer.name for layer in backbone.layers if layer.trainable]
    print(f"{len(unfrozen)} couches dégelées (hors BatchNorm) :")
    print(", ".join(unfrozen))
    params_finetune = count_params(model)
    print(params_finetune)
    '''),
    md('''
    ### Schéma : ce qui change à l'étape 2

    Les deux étapes sont côte à côte. Le fine-tuning ne touche qu'une petite zone à la fin du backbone (en
    orange), la plus spécialisée, tandis que les étages précédents restent bleus. La flèche rouge remonte
    désormais jusqu'à cette zone. Ces dernières couches sont peu nombreuses mais très larges (jusqu'à
    1 280 canaux) : la part des paramètres entraînables passe ainsi de 0,8 % à 37 %.

    Le zoom détaille la fenêtre `backbone.layers[-30:]` et explique l'écart entre les « 30 dernières
    couches » et les 23 couches listées plus haut. Les 7 BatchNorm de la fenêtre (en bleu foncé) restent
    gelées volontairement : 30 − 7 = 23 couches marquées `trainable`. Parmi ces 23, seules 10 ont des poids,
    les 13 autres (activations, additions, reshape…) n'ont rien à apprendre. Enfin, la fenêtre compte des
    couches et non des blocs : elle commence au milieu du sous-bloc `block6d`, dont la première convolution
    (`block6d_expand_conv`) reste gelée.
    '''),
    code('''
    # Même valeur (30) que dans l'appel à unfreeze_last_layers, pour retrouver les BatchNorm de la fenêtre.
    snapshot_finetune = snapshot_backbone(model, backbone, "Étape 2 — fine-tuning", unfrozen_last=30)
    draw_transfer_steps(snapshot_frozen, snapshot_finetune)
    draw_unfrozen_zoom(snapshot_finetune)
    '''),
    code('''
    start_epoch = len(history_frozen.history["loss"])
    start = time.perf_counter()
    history_finetune = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=start_epoch,
        epochs=start_epoch + 12,
        verbose=2,
        callbacks=callbacks_for(RUN_DIR, "best_model.keras", patience=4, append=True),
    )
    time_finetune_min = (time.perf_counter() - start) / 60
    model.save(RUN_DIR / "final_model.keras")
    print(f"Durée du fine-tuning : {time_finetune_min:.1f} min")
    '''),
    md('''
    ## Courbes d'apprentissage

    La ligne pointillée marque le passage au fine-tuning. Un saut de la validation juste après cette ligne
    indiquerait ce qu'apporte l'adaptation du backbone.
    '''),
    code('''
    plot_history(RUN_DIR / "training_log.csv", "EfficientNetB0 — transfer learning", phase_boundary=start_epoch)
    '''),
    md('''
    ### Analyse des courbes

    À l'étape 1 (époques 1 à 8), la tête seule atteint 0,540 d'accuracy de validation dès la première
    époque. C'est plus que le meilleur score du CNN entraîné de zéro (0,512 au notebook 01, après 21
    époques). Sans aucune adaptation, les représentations ImageNet décrivent donc déjà mieux les produits que
    celles apprises par le CNN. La progression ralentit ensuite (0,569 à l'époque 8), malgré une réduction du
    taux à 2e-4 à l'époque 6 : avec un backbone figé, la tête plafonne vite. La perte de validation reste
    inférieure à celle d'entraînement (1,45 contre 1,47 à l'époque 8), il n'y a donc aucun surapprentissage.

    À l'étape 2 (époques 9 à 20), il n'y a pas de saut juste après la ligne pointillée, mais une progression
    régulière. L'accuracy de validation passe de 0,572 à 0,605 et sa perte de 1,42 à 1,31, avec une
    amélioration à chaque époque. Avec un taux de 1e-5, chaque pas modifie peu les poids, et l'adaptation est
    progressive. La validation ne recule jamais, signe que les représentations pré-entraînées ne sont pas
    détruites.

    Le budget de 12 époques a limité le fine-tuning. Ni l'arrêt anticipé ni la réduction du taux ne se sont
    déclenchés, et le meilleur checkpoint est celui de la dernière époque. Quelques époques de plus
    apporteraient sans doute encore un peu, mais de moins en moins : environ +0,005 d'accuracy par époque au
    début de l'étape 2, +0,0014 à la fin. L'écart entre entraînement et validation s'ouvre aussi (accuracy
    0,636 contre 0,605, perte 1,21 contre 1,31) : le modèle commence à se spécialiser sur les images
    d'entraînement.

    Côté coût, une époque dure environ 5,3 minutes à l'étape 1 et 6 minutes à l'étape 2, contre 3,7 pour le
    CNN. Même gelé, le backbone doit traiter chaque image, et le fine-tuning ajoute le calcul des gradients
    sur 1,5 million de paramètres.
    '''),
    md('''
    ## Évaluation rapide du modèle fine-tuné

    Comme dans le notebook 01, ces scores de validation servent à suivre l'entraînement. Le jeu de test n'est
    pas utilisé ici : le notebook 03 l'évalue une seule fois, pour tous les modèles.
    '''),
    code('''
    model.load_weights(RUN_DIR / "best_model.keras")
    metrics_finetune, y_true, y_pred = evaluate_on_validation(model, val_ds, val_df)
    display(pd.DataFrame({
        "feature extraction": metrics_frozen,
        "fine-tuning": metrics_finetune,
    }).style.format("{:.4f}"))
    print(classification_report(y_true, y_pred, target_names=[str(code) for code in index_to_code]))

    save_run_summary(
        RUN_DIR,
        fine_tuning={
            "epochs_run": len(history_finetune.history["loss"]),
            "train_time_min": round(time_finetune_min, 1),
            "unfrozen_layers": len(unfrozen),
            **params_finetune,
            "validation": metrics_finetune,
        },
    )
    '''),
    md('''
    ### Analyse de l'évaluation

    | Validation | CNN de zéro (notebook 01) | Étape 1 : backbone gelé | Étape 2 : fine-tuning |
    | --- | --- | --- | --- |
    | accuracy | 0,512 | 0,567 | 0,605 |
    | top 3 | 0,733 | 0,784 | 0,813 |
    | F1 pondéré | 0,487 | 0,557 | 0,598 |
    | F1 macro | 0,422 | 0,532 | 0,573 |

    L'essentiel du gain est acquis dès l'étape 1, avec seulement 35 000 paramètres entraînés : +0,07 de F1
    pondéré et +0,11 de F1 macro par rapport au CNN. Le fine-tuning ajoute ensuite +0,04 sur les deux.

    Les petites catégories en profitent le plus. L'écart entre F1 pondéré et F1 macro passe de 0,064 à 0,024.
    Les catégories que le CNN ne retrouvait presque jamais sont désormais reconnues : le rappel passe de 0,03
    à 0,45 pour 1301, de 0,01 à 0,37 pour 2220 et de 0,04 à 0,33 pour 1180. Les représentations ImageNet
    compensent le manque d'exemples, et c'est précisément l'intérêt du transfert. Restent faibles 1281 jeux de
    société enfants (F1 0,31), 2585 outillage de jardin (0,36) et 2582 mobilier de jardin (0,38), visuellement
    proches d'autres catégories (jouets, mobilier).

    Comme dans le notebook 01, ces scores de validation sont légèrement optimistes. Le notebook 03 compare les
    modèles sur le test.
    '''),
], kernel_name="rakuten-metal", display_name="Rakuten TensorFlow Metal")


notebooks["03_evaluer_comparer_et_predire.ipynb"] = notebook([
    md('''
    # 03. Comparer la baseline et les modèles transférés

    Ce notebook évalue sur le jeu de test (10 % des données, découpage de la partie texte, notebook 00) trois
    modèles : le CNN entraîné de zéro (notebook 01, baseline), EfficientNetB0 avec backbone gelé (notebook 02,
    étape 1) et EfficientNetB0 fine-tuné (notebook 02, étape 2).

    Aucune image de test n'a servi à l'entraînement, ni directement ni par une copie identique (notebook 00),
    ni à une décision : choix de l'époque, arrêt anticipé, réglages. Pour la même raison, nous désignons le
    meilleur modèle sur la validation (F1 pondéré enregistré par les notebooks 01 et 02), avant de regarder le
    test.

    Le notebook produit le tableau de progression, les courbes d'apprentissage, l'analyse par classe, la
    matrice de confusion du meilleur modèle et ses erreurs les plus confiantes. Si `data/raw_x_test.csv`
    existe, il produit aussi les prédictions des images du challenge. Nous surveillons le F1 macro pour ne pas
    sacrifier les petites classes.
    '''),
    code(COMMON_CONFIG),
    code(DATASET_FUNCTIONS),
    code(CATEGORY_NAMES),
    code(MODEL_LOADING),
    code('''
    import seaborn as sns
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, top_k_accuracy_score
    '''),
    md('''
    ## 1. Prédictions sur le test

    Nous sauvegardons les probabilités dans `predictions/`, pour que le notebook 04 puisse les réutiliser.
    '''),
    code('''
    missing = set(candidate_experiments) - set(experiments)
    if missing:
        raise FileNotFoundError("Exécuter d'abord les notebooks 01 et 02 : " + ", ".join(sorted(missing)))

    y_true = test_df["class_index"].to_numpy()
    predictions = {}
    loaded_models = {}
    for name, run in experiments.items():
        model = load_evaluation_model(run["path"])
        probabilities = model.predict(make_dataset(test_df), verbose=0)
        predictions[name] = {"probabilities": probabilities, "labels": probabilities.argmax(axis=1)}
        loaded_models[name] = model
        np.savez_compressed(
            PREDICTIONS_DIR / f"test_{name}.npz", Id=test_df["Id"].to_numpy(), probabilities=probabilities
        )
    print(f"{len(test_df):,} images de test prédites par {len(predictions)} modèles")
    '''),
    md('''
    ## 2. Tableau de progression

    Les scores sont mesurés sur le test. La colonne « F1 pondéré (validation) » reprend le score enregistré
    par les notebooks 01 et 02, et c'est lui qui désigne le meilleur modèle. Les paramètres et les durées
    proviennent des mêmes fichiers `run_summary.json`.
    '''),
    code('''
    def run_info(name):
        summary = json.loads((experiments[name]["run_dir"] / "run_summary.json").read_text(encoding="utf-8"))
        if name == "efficientnet_frozen":
            summary = summary["feature_extraction"]
        elif name == "efficientnet_finetuned":
            frozen_time = summary["feature_extraction"]["train_time_min"]
            summary = dict(summary["fine_tuning"])
            summary["train_time_min"] = round(summary["train_time_min"] + frozen_time, 1)
        return summary

    rows = []
    for name, result in predictions.items():
        info = run_info(name)
        rows.append({
            "experiment": name,
            "modèle": experiments[name]["label"],
            "F1 pondéré (validation)": info["validation"]["f1_weighted"],
            "accuracy": accuracy_score(y_true, result["labels"]),
            "top3_accuracy": top_k_accuracy_score(
                y_true, result["probabilities"], k=3, labels=np.arange(NUM_CLASSES)
            ),
            "f1_weighted": f1_score(y_true, result["labels"], average="weighted"),
            "f1_macro": f1_score(y_true, result["labels"], average="macro"),
            "paramètres": loaded_models[name].count_params(),
            "paramètres entraînés": info.get("params_trainable"),
            "durée (min)": info.get("train_time_min"),
        })
    metrics = pd.DataFrame(rows).set_index("experiment")
    metrics.to_csv(ARTIFACTS_DIR / "model_comparison.csv")
    display(metrics.style.format({
        "F1 pondéré (validation)": "{:.4f}",
        "accuracy": "{:.4f}", "top3_accuracy": "{:.4f}", "f1_weighted": "{:.4f}", "f1_macro": "{:.4f}",
        "paramètres": "{:,.0f}", "paramètres entraînés": "{:,.0f}", "durée (min)": "{:.0f}",
    }, na_rep="–"))

    # Le meilleur modèle est choisi sur la validation : le test ne sert qu'à mesurer.
    CHAMPION = metrics["F1 pondéré (validation)"].idxmax()
    BASELINE = "cnn_scratch"
    gain = metrics.loc[CHAMPION, "f1_weighted"] - metrics.loc[BASELINE, "f1_weighted"]
    print(f"Champion (F1 pondéré de validation) : {experiments[CHAMPION]['label']}")
    print(f"Gain sur le test par rapport à la baseline : {gain:+.4f} de F1 pondéré")
    '''),
    code('''
    plot_metrics = metrics[["accuracy", "f1_weighted", "f1_macro"]].rename(index=lambda name: experiments[name]["label"])
    ax = plot_metrics.plot.barh(figsize=(10, 1.2 + 0.9 * len(plot_metrics)), width=0.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score sur le test")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.3)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    ax.set_title("Progression : de la baseline au modèle fine-tuné")
    plt.tight_layout()
    plt.show()
    '''),
    md('''
    ### Analyse

    Validation et test concordent. Les F1 pondérés de test (0,493 ; 0,553 ; 0,594) restent à moins de 0,007
    de ceux de validation (0,487 ; 0,557 ; 0,598), dans un sens comme dans l'autre. L'optimisme dû au choix
    du checkpoint sur la validation est donc négligeable ici. Le classement des trois modèles est le même sur
    les deux jeux : le modèle désigné sur la validation est aussi le meilleur sur le test.

    Le transfert gelé bat déjà la baseline : +0,06 de F1 pondéré et +0,10 de F1 macro, en n'entraînant que
    35 000 paramètres contre 986 000, et en 42 minutes contre 99. La différence vient des représentations
    apprises sur ImageNet, pas du nombre de paramètres entraînés. Le fine-tuning ajoute +0,04 de F1 pondéré
    et de F1 macro, pour 73 minutes de plus.

    Le meilleur modèle donne la bonne catégorie dans 60 % des cas et la place dans son top 3 dans 81 % des
    cas. Pour 27 catégories et à partir de l'image seule, c'est utile pour suggérer des catégories, mais
    insuffisant pour classer automatiquement. Les sections 4 à 6 montrent les confusions que le texte devra
    lever.
    '''),
    md('''
    ## 3. Courbes d'apprentissage

    Accuracy de validation par époque. La ligne pointillée marque le début du fine-tuning d'EfficientNet.
    '''),
    code('''
    fig, ax = plt.subplots(figsize=(10, 4.5))
    curves = {
        "CNN entraîné de zéro": experiments["cnn_scratch"]["run_dir"],
        "EfficientNetB0 (gelé puis fine-tuné)": experiments["efficientnet_finetuned"]["run_dir"],
    }
    for label, run_dir in curves.items():
        log_path = run_dir / "training_log.csv"
        # Relancer un notebook d'entraînement vide ce journal dès la première époque.
        if not log_path.exists() or log_path.stat().st_size == 0:
            print(f"Journal absent ou vide, courbe ignorée : {log_path}")
            continue
        log = pd.read_csv(log_path)
        ax.plot(log["epoch"] + 1, log["val_accuracy"], marker="o", label=label)
    transfer_summary = experiments["efficientnet_finetuned"]["run_dir"] / "run_summary.json"
    if transfer_summary.exists():
        boundary = json.loads(transfer_summary.read_text())["feature_extraction"]["epochs_run"]
        ax.axvline(boundary + 0.5, color="grey", linestyle="--", label="début du fine-tuning")
    ax.set_xlabel("Époque")
    ax.set_ylabel("Accuracy de validation")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()
    '''),
    md('''
    ### Analyse

    Dès sa première époque, EfficientNet gelé (0,540) dépasse le meilleur niveau du CNN (0,513), atteint
    après une vingtaine d'époques. Le CNN plafonne autour de 0,51 à partir de l'époque 10. EfficientNet
    progresse encore à la dernière époque du fine-tuning : un fine-tuning plus long garde une marge.
    '''),
    md('''
    ## 4. Analyse par classe

    Le gain du transfert n'est pas uniforme. La comparaison par classe montre quelles catégories en profitent
    le plus, et lesquelles restent difficiles même pour le meilleur modèle.
    '''),
    code('''
    per_class = pd.DataFrame({
        "prdtypecode": index_to_code,
        "category_name": [category_names[code] for code in index_to_code],
        "support": np.bincount(y_true, minlength=NUM_CLASSES),
    })
    for name, result in predictions.items():
        per_class[f"f1_{name}"] = f1_score(
            y_true, result["labels"], labels=np.arange(NUM_CLASSES), average=None, zero_division=0
        )
    per_class["gain_transfert"] = per_class[f"f1_{CHAMPION}"] - per_class["f1_cnn_scratch"]
    per_class = per_class.sort_values("gain_transfert", ascending=False)
    per_class.to_csv(ARTIFACTS_DIR / "per_class_comparison.csv", index=False)
    display(per_class.style.format({column: "{:.3f}" for column in per_class.columns if column.startswith(("f1_", "gain"))}))
    '''),
    code('''
    ordered = per_class.sort_values(f"f1_{CHAMPION}")
    labels = [f"{code} — {name}" for code, name in zip(ordered["prdtypecode"], ordered["category_name"])]
    positions = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(10, 11))
    ax.barh(positions - 0.2, ordered["f1_cnn_scratch"], height=0.4, label=experiments["cnn_scratch"]["label"])
    ax.barh(positions + 0.2, ordered[f"f1_{CHAMPION}"], height=0.4, label=experiments[CHAMPION]["label"])
    ax.set_yticks(positions, labels, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 sur le test")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title("F1 par catégorie : baseline contre meilleur modèle")
    plt.tight_layout()
    plt.show()
    '''),
    md('''
    ### Analyse

    Le transfert améliore 24 catégories sur 27. Les plus gros gains concernent des catégories petites ou
    hétérogènes que le CNN ne reconnaissait presque jamais : 1301 (F1 de 0,08 à 0,58), 2220 animalerie (de
    0,05 à 0,48), 2585 outillage de jardin (de 0,06 à 0,38) et 1180 figurines et jeux de rôle (de 0,00 à
    0,29).

    Trois catégories reculent : 2905 jeux PC (de 0,74 à 0,64), 10 livres d'occasion (de 0,55 à 0,50) et 2705
    livres neufs (de 0,75 à 0,71). Ce sont des formats très standardisés (boîtier, couverture), que le CNN,
    entraîné uniquement sur ces produits, a bien appris. Les distinguer entre eux tient surtout au texte
    imprimé, pour lequel les représentations ImageNet n'apportent probablement pas d'avantage.

    Restent difficiles, même pour le meilleur modèle, 1180 (F1 0,29), 1281 jeux de société enfants (0,31),
    2585 (0,38) et 2582 mobilier de jardin (0,40). Il faut aussi rester prudent sur les petites catégories :
    1301 n'a que 49 images de test, 1180 en a 73 et 2220, 81. Une image y pèse 1,2 à 2 points de rappel.
    '''),
    md('''## 5. Matrice de confusion et confusions principales du meilleur modèle'''),
    code('''
    champion_pred = predictions[CHAMPION]["labels"]
    matrix = confusion_matrix(y_true, champion_pred, labels=np.arange(NUM_CLASSES), normalize="true")
    plt.figure(figsize=(22, 18))
    sns.heatmap(
        matrix, cmap="Blues", vmin=0, vmax=1,
        xticklabels=readable_class_labels, yticklabels=readable_class_labels,
    )
    plt.title(f"Matrice de confusion normalisée — {experiments[CHAMPION]['label']}")
    plt.xlabel("Catégorie prédite")
    plt.ylabel("Catégorie réelle")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

    counts = confusion_matrix(y_true, champion_pred, labels=np.arange(NUM_CLASSES))
    pairs = [
        {
            "catégorie réelle": readable_class_labels[i],
            "prédite à tort": readable_class_labels[j],
            "images": int(counts[i, j]),
            "part de la classe réelle": matrix[i, j],
        }
        for i in range(NUM_CLASSES) for j in range(NUM_CLASSES) if i != j
    ]
    top_confusions = pd.DataFrame(pairs).sort_values("images", ascending=False).head(10)
    top_confusions.to_csv(ARTIFACTS_DIR / "top_confusions.csv", index=False)
    display(top_confusions.style.format({"part de la classe réelle": "{:.1%}"}).hide(axis="index"))
    '''),
    md('''
    ### Analyse

    Les dix confusions les plus fréquentes forment trois familles de catégories proches.

    Il y a d'abord les imprimés : 2403 (livres, BD et magazines) est pris pour 10 (livres d'occasion, 15 % de
    la catégorie) ou 2280 (journaux d'occasion, 14 %). 2705 (livres neufs) est pris pour 10 (16 %), et 2280
    et 10 sont confondus entre eux (10 et 12 %). Neuf ou d'occasion, livre ou revue : la différence tient à
    l'état ou au contexte de vente, rarement visible sur une photo de couverture.

    Viennent ensuite le mobilier, où 1560 (mobilier général) est pris pour 2060 (décoration, 10 %) et 2582
    (mobilier de jardin) pour 1560 (16 %), puis les jouets, où 1281 (jeux de société enfants) est pris pour
    1280 (jouets, 21 %) et 1280 pour 1300 (modélisme, 10 %) ou 1140 (figurines, 8 %).

    Ces confusions tiennent davantage au découpage métier qu'à la vision, puisque les catégories se
    recouvrent. Le titre et la description du produit devraient lever une bonne partie de ces ambiguïtés, ce
    qui justifie la fusion avec le modèle texte.
    '''),
    md('''
    ## 6. Erreurs les plus confiantes

    Ces exemples révèlent souvent des labels ambigus, des images peu informatives ou des confusions métier
    récurrentes. Le notebook 04 montre, avec Grad-CAM, sur quelles zones le modèle s'est appuyé.
    '''),
    code('''
    champion_proba = predictions[CHAMPION]["probabilities"]
    errors = test_df.copy().reset_index(drop=True)
    errors["true_index"] = y_true
    errors["pred_index"] = champion_pred
    errors["confidence"] = champion_proba.max(axis=1)
    errors = errors.query("true_index != pred_index").sort_values("confidence", ascending=False)

    fig, axes = plt.subplots(3, 4, figsize=(14, 12))
    for ax, row in zip(axes.flat, errors.head(12).itertuples()):
        ax.imshow(plt.imread(row.image_path))
        ax.set_title(
            f"vrai : {short_label(row.true_index)}\\n"
            f"prédit : {short_label(row.pred_index)}\\n"
            f"confiance {row.confidence:.0%}", fontsize=8,
        )
        ax.axis("off")
    plt.tight_layout()
    plt.show()
    '''),
    md('''
    ### Analyse

    Les douze erreurs les plus confiantes (98 à 100 % de confiance) sont rarement de vraies erreurs de vision.

    Cinq coussins étiquetés mobilier général (1560), décoration (2060) ou mobilier de jardin (2582) sont
    prédits « linge de maison, oreillers, coussins » (1920) : la prédiction décrit l'objet, l'étiquette
    reflète le choix du vendeur. Deux cartes à collectionner (Magic, Yu-Gi-Oh) étiquetées jeux de société
    enfants (1281) sont prédites cartes de jeux (1160). Un filtre à sable de piscine étiqueté mobilier de
    jardin (2582) et un matelas gonflable étiqueté jeux de plein air (1302) sont prédits piscine (2583). Un
    babyfoot étiqueté jouets enfants (1280) est prédit 1301 et, malgré son libellé, cette catégorie contient
    aussi des jeux de bar (billard, fléchettes, babyfoot).

    Il reste deux vraies erreurs : un seau de colle (2522) et une boîte de thon (1940) sont prédits piscine
    (2583). Leur forme cylindrique et leurs teintes blanches et bleues rappellent les seaux de produits
    d'entretien de piscine, dans la plus grande catégorie du jeu de données.

    Une partie des erreurs comptées sur le test ne peut donc pas être corrigée à partir de l'image seule :
    l'étiquette dépend d'informations que la photo ne montre pas.
    '''),
    md('''
    ## 7. Prédire les images du challenge (optionnel)

    Les images du challenge (`images/image_test/`) n'ont pas de catégorie connue, elles ne servent donc pas à
    mesurer les performances : ce rôle revient au jeu de test du notebook 00. Cette section attend
    `data/raw_x_test.csv` avec les colonnes `Id`, `imageid` et `productid`. Elle produit
    `submission_image.csv` au format `Id,prdtypecode` et `predictions_image_labeled.csv` avec le libellé
    métier.
    '''),
    code('''
    CHALLENGE_CSV = DATA_DIR / "raw_x_test.csv"
    if not CHALLENGE_CSV.exists():
        print("Étape ignorée : ajouter", CHALLENGE_CSV, "pour prédire les images du challenge.")
    else:
        challenge = pd.read_csv(CHALLENGE_CSV)
        required_columns = {"Id", "imageid", "productid"}
        assert required_columns.issubset(challenge.columns), required_columns - set(challenge.columns)
        challenge["image_path"] = challenge.apply(
            lambda row: str((ROOT / "images" / "image_test" /
                f"image_{row.imageid}_product_{row.productid}.jpg").resolve()), axis=1
        )
        assert challenge["image_path"].map(os.path.isfile).all()
        challenge["class_index"] = 0
        challenge["sample_weight"] = 1.0

        challenge_probabilities = loaded_models[CHAMPION].predict(make_dataset(challenge), verbose=0)
        challenge_codes = [index_to_code[index] for index in challenge_probabilities.argmax(axis=1)]
        submission = pd.DataFrame({"Id": challenge["Id"], "prdtypecode": challenge_codes})
        submission.to_csv(ARTIFACTS_DIR / "submission_image.csv", index=False)

        labeled_predictions = submission.copy()
        labeled_predictions["category_name"] = labeled_predictions["prdtypecode"].map(category_names)
        labeled_predictions.to_csv(ARTIFACTS_DIR / "predictions_image_labeled.csv", index=False)
        display(labeled_predictions.head())
    '''),
], kernel_name="rakuten-metal", display_name="Rakuten TensorFlow Metal")


notebooks["04_interpretabilite_gradcam.ipynb"] = notebook([
    md('''
    # 04. Interprétabilité : Grad-CAM

    Un bon score ne garantit pas que le modèle regarde le produit : il peut s'appuyer sur un fond, un logo ou
    un artefact récurrent. Ce notebook ouvre la boîte noire avec Grad-CAM et compare ce que regardent la
    baseline (CNN de zéro) et le modèle fine-tuné.

    Voici le principe de Grad-CAM (Selvaraju et al., 2017) :

    1. on calcule le score de la classe étudiée, avant le softmax ;
    2. on dérive ce score par rapport aux cartes d'activation de la dernière couche convolutive ;
    3. la moyenne spatiale de ces gradients donne le poids de chaque canal pour cette classe ;
    4. la somme pondérée des cartes, passée dans une ReLU, localise les zones qui augmentent le score ;
    5. la carte est normalisée entre 0 et 1, puis agrandie à 224 × 224 et superposée à l'image.

    La dernière couche convolutive offre le meilleur compromis entre sens sémantique et résolution spatiale.
    Cette résolution diffère selon le modèle : 14 × 14 pour le CNN de zéro, 7 × 7 pour EfficientNetB0. Les
    cartes d'EfficientNet sont donc plus grossières.

    Le notebook se termine par un test de fidélité : masquer les zones désignées par Grad-CAM doit faire
    chuter la confiance du modèle bien plus que masquer d'autres zones de même taille.
    '''),
    code(COMMON_CONFIG),
    code(DATASET_FUNCTIONS),
    code(CATEGORY_NAMES),
    code(MODEL_LOADING),
    md('''## 1. Charger les modèles et leurs prédictions'''),
    code('''
    GRADCAM_MODELS = ["cnn_scratch", "efficientnet_finetuned"]
    missing = [name for name in GRADCAM_MODELS if name not in experiments]
    if missing:
        raise FileNotFoundError(f"Modèles absents : {missing}. Exécuter les notebooks 01 et 02.")

    models = {name: load_evaluation_model(experiments[name]["path"]) for name in GRADCAM_MODELS}
    labels = {name: experiments[name]["label"] for name in GRADCAM_MODELS}

    test = test_df.reset_index(drop=True)
    y_true = test["class_index"].to_numpy()
    probabilities = {}
    for name in GRADCAM_MODELS:
        cached = PREDICTIONS_DIR / f"test_{name}.npz"
        if cached.exists() and np.array_equal(np.load(cached)["Id"], test["Id"].to_numpy()):
            probabilities[name] = np.load(cached)["probabilities"]
        else:
            probabilities[name] = models[name].predict(make_dataset(test), verbose=0)
        test[f"pred_{name}"] = probabilities[name].argmax(axis=1)
        test[f"conf_{name}"] = probabilities[name].max(axis=1)
        print(f"{labels[name]} : accuracy {np.mean(test[f'pred_{name}'] == y_true):.3f}")
    '''),
    md('''
    ## 2. Implémentation

    Nous découpons le modèle en deux : le corps convolutif (`features` pour le CNN, `efficientnetb0` pour le
    modèle transféré), puis la tête. Le score avant softmax est recalculé à partir des poids de la couche
    dense, ce qui évite la saturation du softmax. Nous ignorons l'augmentation, qui est inactive en
    inférence.
    '''),
    code('''
    def load_images(paths):
        return np.stack([
            decode_resize(path, 0, 1.0)[0].numpy() for path in paths
        ])

    def gradcam(name, images, class_indices=None):
        """Retourne les cartes Grad-CAM (N, 224, 224), les probabilités et les classes expliquées."""
        model = models[name]
        feature_model = model.get_layer(experiments[name]["gradcam_layer"])
        pooling = model.get_layer("global_average_pooling")
        classifier = model.get_layer("prdtypecode")
        x = tf.convert_to_tensor(images, tf.float32)
        with tf.GradientTape() as tape:
            feature_maps = feature_model(x, training=False)
            tape.watch(feature_maps)
            logits = tf.matmul(pooling(feature_maps), classifier.kernel) + classifier.bias
            if class_indices is None:
                class_indices = tf.argmax(logits, axis=1)
            class_indices = tf.cast(class_indices, tf.int32)
            scores = tf.gather(logits, class_indices, batch_dims=1)
        gradients = tape.gradient(scores, feature_maps)
        channel_weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
        cams = tf.nn.relu(tf.reduce_sum(channel_weights * feature_maps, axis=-1))
        cams = cams / (tf.reduce_max(cams, axis=(1, 2), keepdims=True) + 1e-8)
        cams = tf.image.resize(cams[..., None], TARGET_SIZE, method="bilinear")[..., 0]
        return cams.numpy(), tf.nn.softmax(logits).numpy(), class_indices.numpy()

    def show_cam(ax, image, cam, title):
        ax.imshow(image.astype("uint8"))
        ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    def prediction_title(name, row):
        pred = getattr(row, f"pred_{name}")
        mark = "✓" if pred == row.class_index else "✗"
        return f"{labels[name]}\\n{mark} {short_label(pred)} ({getattr(row, f'conf_{name}'):.0%})"

    def compare_models(rows, title):
        rows = list(rows.itertuples())
        if not rows:
            print(f"Aucune image pour : {title}")
            return
        images = load_images([row.image_path for row in rows])
        cams = {name: gradcam(name, images)[0] for name in GRADCAM_MODELS}
        fig, axes = plt.subplots(len(rows), 3, figsize=(11, 3.6 * len(rows)))
        axes = np.atleast_2d(axes)
        for i, row in enumerate(rows):
            axes[i, 0].imshow(images[i].astype("uint8"))
            axes[i, 0].set_title(f"Image — vraie classe\\n{short_label(row.class_index)}", fontsize=8)
            axes[i, 0].axis("off")
            for j, name in enumerate(GRADCAM_MODELS, start=1):
                show_cam(axes[i, j], images[i], cams[name][i], prediction_title(name, row))
        fig.suptitle(title, fontsize=12)
        plt.tight_layout(rect=(0, 0, 1, 1 - 0.6 / fig.get_figheight()))
        plt.show()
    '''),
    md('''
    ## 3. Quand les deux modèles ont raison

    Nous comparons les cartes de huit images de catégories différentes, bien classées par les deux modèles.
    Nous nous attendons à ce que le modèle fine-tuné se concentre davantage sur l'objet, là où le CNN de zéro
    peut s'appuyer sur des indices diffus (fond, couleur dominante, bords de l'image).
    '''),
    code('''
    both_right = test[(test["pred_cnn_scratch"] == y_true) & (test["pred_efficientnet_finetuned"] == y_true)]
    sample_both = (
        both_right.sample(frac=1, random_state=SEED)
        .groupby("class_index").head(1)
        .head(8)
    )
    compare_models(sample_both, "Images bien classées par les deux modèles")
    '''),
    md('''
    ### Analyse

    Les deux modèles regardent en général le produit : la tente (2582), la couverture du coffret (2403), la
    piscine tubulaire (2583). Les cartes d'EfficientNet sont plus étalées. Leur grille de 7 × 7 est deux fois
    moins fine que celle du CNN (14 × 14), et elles débordent souvent sur le fond, comme pour le journal
    (2280). Pour la carte Pokémon (1160), les zones chaudes suivent le cadre jaune, indice caractéristique de
    ce type de carte.

    Le CNN se fixe parfois hors de l'objet : pour le livre neuf (2705), sa zone la plus chaude est sur le fond
    blanc, sous le livre. Pour l'accessoire de drone (1300), les deux modèles s'appuient en partie sur le
    texte imprimé en haut de l'image.

    Enfin, chaque carte est normalisée par son propre maximum. Une zone rouge est donc la plus importante de
    cette image, pas forcément importante dans l'absolu. Le test de fidélité (section 7) mesure ce point.
    '''),
    md('''
    ## 4. Ce que le transfert corrige

    Ces images sont mal classées par le CNN de zéro mais bien classées par le modèle fine-tuné. La
    comparaison des cartes montre l'indice que la baseline a manqué.
    '''),
    code('''
    fixed = test[(test["pred_cnn_scratch"] != y_true) & (test["pred_efficientnet_finetuned"] == y_true)]
    print(f"{len(fixed):,} images corrigées par le transfert ({len(fixed) / len(test):.1%} du test)")
    broken = test[(test["pred_cnn_scratch"] == y_true) & (test["pred_efficientnet_finetuned"] != y_true)]
    print(f"{len(broken):,} images dégradées par le transfert ({len(broken) / len(test):.1%} du test)")
    sample_fixed = fixed.sort_values("conf_efficientnet_finetuned", ascending=False).groupby(
        "class_index", group_keys=False).head(1).head(6)
    compare_models(sample_fixed, "Erreurs de la baseline corrigées par le transfer learning")
    '''),
    md('''
    ### Analyse

    Le transfert corrige 1 167 images (15,9 % du test) et en dégrade 563 (7,7 %), soit 604 images gagnées.
    C'est exactement l'écart d'accuracy entre les deux modèles (+8,2 points).

    Dans ces exemples, l'erreur du CNN vient d'une zone mal choisie : le bord du spa et le dallage (prédit
    mobilier de jardin), le cadre et les pastilles de la carte de football (prédit jeux vidéo), le « 3# » et
    l'hameçon du leurre (prédit mobilier), le siège auto plutôt que la poussette (prédit accessoires gaming).
    Le modèle fine-tuné se place sur l'objet caractéristique : le rebord du spa, le joueur, le corps du
    leurre, la capote de la poussette.

    Un contre-exemple : pour le coussin de Pâques, la carte du modèle fine-tuné se concentre sur le bord
    droit, hors du coussin, pour une réponse juste à 99 %. Une bonne réponse ne garantit pas un bon
    raisonnement, et c'est l'objet du test de fidélité (section 7).
    '''),
    md('''
    ## 5. Erreurs confiantes du modèle fine-tuné

    Pour chaque erreur, nous affichons deux cartes : les zones qui soutiennent la classe prédite et celles
    qui soutiennent la classe réelle. Si les deux pointent vers le même objet, l'image est ambiguë entre les
    deux catégories. Si la classe prédite s'appuie sur un détail secondaire, le modèle a suivi un indice
    trompeur.
    '''),
    code('''
    name = "efficientnet_finetuned"
    wrong = test[test[f"pred_{name}"] != y_true].sort_values(f"conf_{name}", ascending=False)
    wrong = wrong.groupby("class_index", group_keys=False).head(1).head(6)
    images = load_images(wrong["image_path"])
    cams_pred, probs, _ = gradcam(name, images)
    cams_true, _, _ = gradcam(name, images, wrong["class_index"].to_numpy())

    fig, axes = plt.subplots(len(wrong), 3, figsize=(11, 3.6 * len(wrong)))
    axes = np.atleast_2d(axes)
    for i, row in enumerate(wrong.itertuples()):
        pred = getattr(row, f"pred_{name}")
        axes[i, 0].imshow(images[i].astype("uint8"))
        axes[i, 0].set_title("Image", fontsize=8)
        axes[i, 0].axis("off")
        show_cam(axes[i, 1], images[i], cams_pred[i],
                 f"Classe prédite : {short_label(pred)}\\n(probabilité {probs[i, pred]:.0%})")
        show_cam(axes[i, 2], images[i], cams_true[i],
                 f"Classe réelle : {short_label(row.class_index)}\\n(probabilité {probs[i, row.class_index]:.0%})")
    fig.suptitle("Erreurs confiantes : indices pour la classe prédite et pour la classe réelle", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.6 / fig.get_figheight()))
    plt.show()
    '''),
    md('''
    ### Analyse

    La carte de la classe prédite est sur l'objet : le coussin, le filtre, le seau, la carte, le matelas.
    Celle de la classe réelle est diffuse et rejetée vers les bords, avec une probabilité de 0 à 1 % : l'image
    ne contient aucun indice visuel en faveur de la catégorie réelle.

    Plusieurs étiquettes sont discutables : coussins classés mobilier général (1560) ou décoration (2060),
    carte Magic classée jeux de société enfants (1281), filtre à sable de piscine classé mobilier de jardin
    (2582). Le modèle prédit ce que montre la photo, alors que l'étiquette dépend du vendeur.

    Deux cas méritent d'être détaillés. Le seau de colle (2522, prédit piscine) est une vraie erreur : la
    carte se concentre sur le couvercle et le haut du seau, une forme courante parmi les produits d'entretien
    de piscine. Pour le matelas gonflable (1302, prédit piscine), les deux cartes couvrent le matelas et
    l'eau. L'image convient aux deux catégories, et seul le texte peut trancher.
    '''),
    md('''
    ## 6. Une carte par catégorie

    Pour chaque catégorie, nous affichons l'image la mieux reconnue par le modèle fine-tuné. Ces cartes
    résument les indices visuels typiques de chaque classe : couverture d'un livre, forme d'un meuble,
    emballage, etc.
    '''),
    code('''
    best_per_class = (
        test[test["pred_efficientnet_finetuned"] == y_true]
        .sort_values("conf_efficientnet_finetuned", ascending=False)
        .groupby("class_index").head(1)
        .sort_values("class_index")
    )
    images = load_images(best_per_class["image_path"])
    cams, _, _ = gradcam("efficientnet_finetuned", images)
    fig, axes = plt.subplots(5, 6, figsize=(18, 16))
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, cam, row in zip(axes.flat, images, cams, best_per_class.itertuples()):
        show_cam(ax, image, cam, f"{short_label(row.class_index)}\\n({row.conf_efficientnet_finetuned:.0%})")
    fig.suptitle("Grad-CAM du modèle fine-tuné — exemple le plus confiant de chaque catégorie", fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.6 / fig.get_figheight()))
    plt.show()
    '''),
    md('''
    ### Analyse

    Pour la plupart des catégories, la zone la plus chaude est sur l'objet : boutons de la manette (50),
    écran de la console (60), figurine (1180), peluche (1280), drone (1300), leurre (1302), chaise (1560),
    stylo (2522), rebord de la piscine (2583).

    Pour les imprimés (10, 2280, 2403, 2705), la carte couvre la page ou le haut de la couverture : le modèle
    reconnaît une mise en page plutôt qu'un objet. C'est cohérent avec les confusions entre ces catégories
    (notebook 03), que l'image seule ne permet pas de lever. Pour quelques catégories, la carte s'étend aux
    bords : coussin (1920, coins et contour), boîte de jeu (1281), bavoir (1320). La silhouette de l'objet
    est alors l'indice principal.

    La catégorie 1301 est un cas à part : l'exemple le plus confiant est une table de billard, alors que le
    libellé parle de chaussettes pour bébé. Elle regroupe les deux familles de produits.
    '''),
    md('''
    ## 7. Test de fidélité des zones Grad-CAM

    Une carte peut être jolie sans refléter le raisonnement du modèle. Pour le vérifier, nous masquons 20 %
    des pixels de chaque image (remplacés par la couleur moyenne de l'image) selon trois stratégies, puis nous
    mesurons la chute de probabilité de la classe initialement prédite. La première stratégie masque les
    zones les plus importantes selon Grad-CAM. La deuxième masque une zone Grad-CAM d'une autre image : le
    masque a la même forme, mais il est placé sans lien avec l'image, ce qui sert de témoin. La troisième
    masque les zones les moins importantes selon Grad-CAM.

    Si Grad-CAM est fidèle, la première stratégie doit faire chuter la confiance bien plus que les deux
    autres. L'échantillon compte jusqu'à 20 images par catégorie.
    '''),
    code('''
    MASK_FRACTION = 0.20
    rng = np.random.default_rng(SEED)
    fidelity_sample = test.sample(frac=1, random_state=SEED).groupby("class_index").head(20)

    def mask_by_cam(images, cams, mode):
        flat = cams.reshape(len(cams), -1) + rng.uniform(0, 1e-6, size=(len(cams), cams[0].size))
        k = int(MASK_FRACTION * flat.shape[1])
        order = np.argsort(-flat if mode == "top" else flat, axis=1)[:, :k]
        mask = np.zeros_like(flat, dtype=bool)
        np.put_along_axis(mask, order, True, axis=1)
        mask = mask.reshape(cams.shape)[..., None]
        fill = images.mean(axis=(1, 2), keepdims=True)
        return np.where(mask, fill, images)

    fidelity_rows = []
    for name in GRADCAM_MODELS:
        for start in range(0, len(fidelity_sample), BATCH_SIZE):
            batch = fidelity_sample.iloc[start:start + BATCH_SIZE]
            images = load_images(batch["image_path"])
            cams, probs, classes = gradcam(name, images)
            base = probs[np.arange(len(batch)), classes]
            variants = {
                "zones les plus importantes": mask_by_cam(images, cams, "top"),
                "zones d'une autre image (témoin)": mask_by_cam(images, np.roll(cams, 1, axis=0), "top"),
                "zones les moins importantes": mask_by_cam(images, cams, "bottom"),
            }
            for strategy, masked in variants.items():
                masked_probs = models[name].predict_on_batch(masked)
                masked_probs = np.asarray(masked_probs)
                fidelity_rows.append(pd.DataFrame({
                    "modèle": labels[name],
                    "masque": strategy,
                    "chute de confiance": base - masked_probs[np.arange(len(batch)), classes],
                    "prédiction changée": masked_probs.argmax(axis=1) != classes,
                }))

    fidelity = pd.concat(fidelity_rows, ignore_index=True)
    fidelity_summary = fidelity.groupby(["modèle", "masque"], sort=False).mean()
    fidelity_summary.to_csv(ARTIFACTS_DIR / "gradcam_fidelity.csv")
    display(fidelity_summary.style.format({"chute de confiance": "{:+.3f}", "prédiction changée": "{:.1%}"}))
    print(f"Images testées par modèle : {len(fidelity_sample)}")
    '''),
    code('''
    from matplotlib.ticker import PercentFormatter

    ax = fidelity_summary["prédiction changée"].unstack("masque").plot.barh(figsize=(10, 3.8), width=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Part des prédictions changées après masquage de 20 % des pixels")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="x", alpha=0.3)
    for container in ax.containers:
        ax.bar_label(container, fmt=lambda value: f"{value:.0%}", fontsize=8, padding=2)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Fidélité de Grad-CAM")
    plt.tight_layout()
    plt.show()
    '''),
    md('''
    ### Analyse

    Grad-CAM est fidèle pour les deux modèles. Masquer les 20 % de pixels jugés les plus importants change la
    prédiction dans 76 % des cas pour le CNN et 61 % pour EfficientNet. Avec le masque témoin, c'est 48 % et
    40 %, et en masquant les zones les moins importantes, 28 % et 33 %. La chute de confiance suit le même
    ordre : 0,33, 0,18 et 0,05 pour le CNN ; 0,36, 0,18 et 0,12 pour EfficientNet.

    Seul l'écart au témoin mesure la fidélité. Le témoin change déjà 40 à 48 % des prédictions : remplacer un
    cinquième de l'image par une couleur unie est une perturbation forte, que le modèle n'a jamais vue à
    l'entraînement. L'écart au témoin est de 28 points pour le CNN et de 21,5 pour EfficientNet.

    EfficientNet résiste mieux au masquage : sa prédiction change moins souvent, avec le masque principal
    comme avec le témoin. Sa chute de confiance est pourtant un peu plus forte (0,36 contre 0,33).
    Probablement plus confiant au départ, il perd davantage de probabilité sans changer de réponse. Ses zones
    « les moins importantes » le sont aussi moins nettement (33 % de prédictions changées, contre 28 % pour
    le CNN) : avec une grille de 7 × 7, ces zones débordent plus souvent sur l'objet.

    Les cartes des sections précédentes montrent donc bien les zones dont dépend la décision. La principale
    limite est la résolution grossière des cartes d'EfficientNet.
    '''),
], kernel_name="rakuten-metal", display_name="Rakuten TensorFlow Metal")


def has_outputs(path: Path) -> bool:
    content = json.loads(path.read_text(encoding="utf-8"))
    return any(cell.get("outputs") for cell in content["cells"] if cell["cell_type"] == "code")


if __name__ == "__main__":
    # Usage : python tools/build_image_classification_notebooks.py [--force] [notebook.ipynb ...]
    force = "--force" in sys.argv
    selected = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    unknown = set(selected) - set(notebooks)
    if unknown:
        sys.exit(f"Notebooks inconnus : {sorted(unknown)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, content in notebooks.items():
        if selected and filename not in selected:
            continue
        target = OUT / filename
        if target.exists() and has_outputs(target) and not force:
            # Ne jamais effacer des résultats d'entraînement par une simple régénération.
            print("Ignoré (contient des sorties, utiliser --force) :", target)
            continue
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(content, handle, ensure_ascii=False, indent=1)
        print("Écrit :", target)
