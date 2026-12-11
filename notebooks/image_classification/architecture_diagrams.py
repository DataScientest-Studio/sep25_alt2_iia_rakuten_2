"""Schémas d'architecture des modèles image, dessinés à partir des modèles Keras eux-mêmes.

Les schémas lisent l'état réel des couches (formes de sortie, nombre de paramètres, drapeau
``trainable``) au lieu de le recopier à la main : si le code des modèles change, les figures suivent.

- ``draw_cnn_architecture(model)`` : CNN du notebook 01, entièrement entraînable.
- ``snapshot_backbone(model, backbone)`` : fige l'état gelé/entraînable d'un backbone à un instant donné.
- ``draw_transfer_steps(*snapshots)`` : une ligne par étape du transfer learning (notebook 02).
- ``draw_unfrozen_zoom(snapshot)`` : détail couche par couche de la fin du backbone.

Par transparence : ce module a été généré par Claude (Anthropic).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Patch, Polygon, Rectangle

# Bleu (gelé) et orange (appris) restent distinguables pour les daltonismes les plus courants.
COLORS = {
    "entrainable": "#e8743b",
    "gelee": "#7fa7d1",
    "bn_gelee": "#1f4e79",
    "sans_poids": "#e3e3e3",
    "operation": "#ffffff",
    "texte": "#222222",
    "secondaire": "#666666",
    "gradient": "#c0392b",
}
STATE_LABELS = {
    "entrainable": "poids appris pendant l'entraînement",
    "gelee": "poids gelés (ImageNet, inchangés)",
    "bn_gelee": "BatchNorm gardée gelée dans la zone dégelée",
    "sans_poids": "couche sans poids (activation, addition, pooling…)",
}


def _fmt_int(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _fmt_params(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f} M param.".replace(".", ",")
    if value >= 1_000:
        return f"{value / 1_000:.0f} k param."
    return f"{value} param."


def _shape_text(shape) -> str:
    dims = [int(d) for d in shape[1:]]
    return " × ".join(str(d) for d in dims)


def _n_params(layer) -> int:
    return int(sum(np.prod(w.shape) for w in layer.weights))


def _n_trainable(layer) -> int:
    return int(sum(np.prod(w.shape) for w in layer.trainable_weights))


def _arrow(ax, start, end, color, style="-|>", lw=1.4, ls="-", mutation=12):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=mutation, color=color, lw=lw, linestyle=ls,
        shrinkA=0, shrinkB=0,
    ))


def _volume(ax, x, y_mid, thickness, height, color, depth=None):
    """Dessine une carte de features en pseudo-3D : hauteur = résolution, épaisseur = nombre de canaux."""
    depth = height * 0.35 if depth is None else depth
    dx, dy = depth * 0.6, depth * 0.45
    y0 = y_mid - height / 2
    front = Rectangle((x, y0), thickness, height, facecolor=color, edgecolor="#333333", lw=0.8)
    top = Polygon([(x, y0 + height), (x + dx, y0 + height + dy), (x + thickness + dx, y0 + height + dy),
                   (x + thickness, y0 + height)], closed=True, facecolor=color, edgecolor="#333333", lw=0.8)
    side = Polygon([(x + thickness, y0), (x + thickness + dx, y0 + dy), (x + thickness + dx, y0 + height + dy),
                    (x + thickness, y0 + height)], closed=True, facecolor=color, edgecolor="#333333", lw=0.8)
    for patch in (side, top, front):
        ax.add_patch(patch)
    top.set_alpha(0.75)
    side.set_alpha(0.55)
    return x + thickness + dx, y0 + height + dy


def _op_box(ax, x, y_mid, width, height, text, color=None, fontsize=8):
    color = COLORS["operation"] if color is None else color
    ax.add_patch(Rectangle((x, y_mid - height / 2), width, height, facecolor=color,
                           edgecolor="#555555", lw=0.8, linestyle="--" if color == COLORS["operation"] else "-"))
    ax.text(x + width / 2, y_mid, text, ha="center", va="center", fontsize=fontsize, color=COLORS["texte"])
    return x + width


# ---------------------------------------------------------------------------------------------
# Notebook 01 — CNN entraîné de zéro
# ---------------------------------------------------------------------------------------------

def draw_cnn_architecture(model, show=True):
    """Schéma du CNN : volumes de features bloc par bloc, tous entraînables."""
    from keras import layers as keras_layers

    features = model.get_layer("features")
    blocks: dict[str, list] = {}
    for layer in features.layers:
        match = re.match(r"(block\d+)_", layer.name)
        if match:
            blocks.setdefault(match.group(1), []).append(layer)

    fig, ax = plt.subplots(figsize=(15, 6.2))
    y_mid = 3.2
    x = 0.2

    # Entrée.
    input_shape = model.input.shape
    h_in = 3.0
    x_end, _ = _volume(ax, x, y_mid, 0.12, h_in, COLORS["sans_poids"])
    ax.text(x + 0.3, y_mid + h_in / 2 + 1.0, "Image", ha="center", fontsize=9, weight="bold")
    ax.text(x + 0.3, y_mid - h_in / 2 - 0.35, _shape_text(input_shape), ha="center", fontsize=8)
    x = x_end + 0.35

    _arrow(ax, (x - 0.3, y_mid), (x - 0.02, y_mid), COLORS["secondaire"])
    x = _op_box(ax, x, y_mid, 1.45, 1.1, "Augmentation\n(rotation, zoom,\ncontraste)", fontsize=7) + 0.1
    _arrow(ax, (x, y_mid), (x + 0.25, y_mid), COLORS["secondaire"])
    x = _op_box(ax, x + 0.27, y_mid, 1.0, 1.1, "Rescaling\n÷ 255", fontsize=7) + 0.35

    total_params = 0
    first_block_x = x
    for name, block_layers in blocks.items():
        out_shape = block_layers[-1].output.shape
        conv = next(layer for layer in block_layers if isinstance(layer, keras_layers.Conv2D))
        filters, stride = conv.filters, conv.strides[0]
        pooled = any("pool" in layer.name for layer in block_layers)
        params = sum(_n_params(layer) for layer in block_layers)
        total_params += params

        spatial, channels = int(out_shape[1]), int(out_shape[-1])
        height = 0.7 + 2.3 * np.sqrt(spatial / 224)
        thickness = 0.09 * np.log2(channels)
        _arrow(ax, (x - 0.3, y_mid), (x - 0.02, y_mid), COLORS["secondaire"])
        x_end, y_top = _volume(ax, x, y_mid, thickness, height, COLORS["entrainable"])

        label = f"Bloc {name[5:]}"
        detail = f"{filters} filtres 3×3" + (f"\nstride {stride}" if stride > 1 else "")
        detail += "\nBN + ReLU" + ("\nMaxPool ÷2" if pooled else "")
        ax.text((x + x_end) / 2, 6.0, label, ha="center", fontsize=9, weight="bold")
        ax.text((x + x_end) / 2, 5.95, detail, ha="center", va="top", fontsize=7, color=COLORS["secondaire"])
        ax.text((x + x_end) / 2, y_mid - height / 2 - 0.35, _shape_text(out_shape), ha="center", fontsize=8)
        ax.text((x + x_end) / 2, y_mid - height / 2 - 0.7, _fmt_params(params), ha="center", fontsize=7,
                color=COLORS["secondaire"])
        last_block = (x, x_end, height)
        x = x_end + 0.75

    # Sortie du dernier bloc utilisée par Grad-CAM.
    bx0, bx1, bh = last_block
    ax.annotate("lue par Grad-CAM\n(notebook 04)", xy=((bx0 + bx1) / 2, y_mid - bh / 2 - 1.0),
                xytext=((bx0 + bx1) / 2, 0.55), ha="center", fontsize=7, color=COLORS["secondaire"],
                arrowprops=dict(arrowstyle="-", color=COLORS["secondaire"], lw=0.6))

    # Tête de classification.
    head_params = 0
    _arrow(ax, (x - 0.3, y_mid), (x - 0.02, y_mid), COLORS["secondaire"])
    x = _op_box(ax, x, y_mid, 1.05, 1.1, "Global\nAverage\nPooling", fontsize=7)
    ax.text(x - 0.525, y_mid - 0.95, f"→ {_shape_text(model.get_layer('global_average_pooling').output.shape)}",
            ha="center", fontsize=8)
    _arrow(ax, (x, y_mid), (x + 0.25, y_mid), COLORS["secondaire"])
    x = _op_box(ax, x + 0.27, y_mid, 0.8, 1.1, "Dropout\n30 %", fontsize=7)
    dense = model.get_layer("prdtypecode")
    head_params += _n_params(dense)
    total_params += head_params
    _arrow(ax, (x, y_mid), (x + 0.25, y_mid), COLORS["secondaire"])
    x_dense = x + 0.27
    x = _op_box(ax, x_dense, y_mid, 1.25, 1.6, f"Dense\n{dense.units} classes\nsoftmax", color=COLORS["entrainable"],
                fontsize=7)
    ax.text(x_dense + 0.625, y_mid - 1.15, _fmt_params(head_params), ha="center", fontsize=7, color=COLORS["secondaire"])
    ax.text(x_dense + 0.625, 6.0, "Tête", ha="center", fontsize=9, weight="bold")

    # Sens des calculs et rétropropagation.
    _arrow(ax, (first_block_x, 6.95), (x, 6.95), COLORS["secondaire"], lw=1)
    ax.text((first_block_x + x) / 2, 7.05, "propagation avant : l'image traverse tout le réseau",
            ha="center", va="bottom", fontsize=8, color=COLORS["secondaire"])
    _arrow(ax, (x, -0.15), (first_block_x, -0.15), COLORS["gradient"], lw=1.6, ls="--")
    ax.text((first_block_x + x) / 2, -0.3,
            "rétropropagation : l'erreur remonte jusqu'au bloc 1 et TOUS les poids sont mis à jour "
            "(initialisés au hasard)", ha="center", va="top", fontsize=8, color=COLORS["gradient"])

    entrainables = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    ax.set_title(
        f"CNN entraîné de zéro — {_fmt_int(entrainables)} paramètres entraînables sur "
        f"{_fmt_int(model.count_params())}\n(hauteur d'un volume ∝ résolution, épaisseur ∝ nombre de filtres ; "
        "l'écart restant correspond aux moyennes/variances des BatchNorm, calculées et non apprises)",
        fontsize=10, loc="left",
    )
    ax.legend(handles=[
        Patch(facecolor=COLORS["entrainable"], edgecolor="#333333", label="couche à poids entraînables"),
        Patch(facecolor="white", edgecolor="#555555", linestyle="--", label="opération sans poids"),
    ], loc="lower right", fontsize=8, frameon=False, bbox_to_anchor=(1.0, -0.12))
    ax.set_xlim(-0.1, x + 0.2)
    ax.set_ylim(-0.9, 7.6)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    if show:
        plt.show()
        return None
    return fig


# ---------------------------------------------------------------------------------------------
# Notebook 02 — transfer learning EfficientNetB0
# ---------------------------------------------------------------------------------------------

@dataclass
class BackboneSnapshot:
    """État gelé/entraînable du backbone à une étape donnée de l'entraînement."""

    title: str
    learning_rate: float
    unfrozen_last: int
    names: list[str]
    flags: list[bool]
    stages: list[str]
    states: list[str]
    out_shapes: list[str]
    params_trainable: int
    params_total: int
    head: list[dict] = field(default_factory=list)


def _stage_of(name: str) -> str:
    match = re.match(r"block(\d)", name)
    if match:
        return f"block{match.group(1)}"
    if name.startswith("top_"):
        return "top"
    return "stem"


def snapshot_backbone(model, backbone, title, learning_rate=None, unfrozen_last=0):
    """Lit l'état courant de chaque couche du backbone ; à appeler après chaque changement de ``trainable``.

    ``unfrozen_last`` est le ``count`` passé à ``unfreeze_last_layers`` (0 tant que tout est gelé) : il sert
    seulement à repérer les BatchNorm de la fenêtre dégelée, que leur drapeau ne distingue pas des autres.
    Sans ``learning_rate``, le taux est lu dans l'optimiseur du modèle compilé.
    """
    from keras import layers as keras_layers

    if learning_rate is None:
        learning_rate = float(np.asarray(model.optimizer.learning_rate))

    backbone_layers = backbone.layers
    window_start = len(backbone_layers) - unfrozen_last if unfrozen_last else None

    states = []
    for index, layer in enumerate(backbone_layers):
        if not layer.weights:
            states.append("sans_poids")
        elif layer.trainable:
            states.append("entrainable")
        elif (isinstance(layer, keras_layers.BatchNormalization) and window_start is not None
              and index >= window_start):
            states.append("bn_gelee")
        else:
            states.append("gelee")

    head = []
    for layer in model.layers[model.layers.index(backbone) + 1:]:
        head.append({"name": layer.name, "kind": type(layer).__name__, "params": _n_params(layer),
                     "trainable": _n_trainable(layer) > 0, "units": getattr(layer, "units", None),
                     "rate": getattr(layer, "rate", None)})

    return BackboneSnapshot(
        title=title,
        learning_rate=learning_rate,
        unfrozen_last=unfrozen_last,
        names=[layer.name for layer in backbone_layers],
        flags=[bool(layer.trainable) for layer in backbone_layers],
        stages=[_stage_of(layer.name) for layer in backbone_layers],
        states=states,
        out_shapes=[_shape_text(layer.output.shape) for layer in backbone_layers],
        params_trainable=int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        params_total=int(model.count_params()),
        head=head,
    )


STAGE_TITLES = {"stem": "Stem", "top": "Top", **{f"block{i}": f"Bloc {i}" for i in range(1, 8)}}


def _draw_snapshot_row(ax, snap: BackboneSnapshot, y_mid, show_stage_titles):
    height = 1.3
    x = 0.0
    x = _op_box(ax, x, y_mid, 1.0, 0.9, "Image\n224×224×3", color=COLORS["sans_poids"], fontsize=7)
    _arrow(ax, (x, y_mid), (x + 0.22, y_mid), COLORS["secondaire"])
    x = _op_box(ax, x + 0.24, y_mid, 1.0, 0.9, "Augmentation", fontsize=7) + 0.3
    _arrow(ax, (x - 0.28, y_mid), (x - 0.02, y_mid), COLORS["secondaire"])

    # Backbone : une bande par couche, regroupées par étage.
    layer_width = 0.05
    backbone_x0 = x
    stage_bounds = []
    for stage in dict.fromkeys(snap.stages):
        indices = [i for i, s in enumerate(snap.stages) if s == stage]
        x_stage = x
        for index in indices:
            ax.add_patch(Rectangle((x, y_mid - height / 2), layer_width, height,
                                   facecolor=COLORS[snap.states[index]], edgecolor="none"))
            x += layer_width
        ax.add_patch(Rectangle((x_stage, y_mid - height / 2), x - x_stage, height, facecolor="none",
                               edgecolor="#333333", lw=0.9))
        stage_bounds.append((stage, x_stage, x, indices))
        x += 0.08
    backbone_x1 = x - 0.08

    lowered = False
    for stage, x0, x1, indices in stage_bounds:
        if show_stage_titles:
            ax.text((x0 + x1) / 2, y_mid + height / 2 + 0.12, STAGE_TITLES[stage], ha="center", va="bottom",
                    fontsize=7, weight="bold")
            # Étages étroits : on décale une étiquette sur deux pour éviter les chevauchements.
            lowered = (x1 - x0 < 1.0) and not lowered
            ax.text((x0 + x1) / 2, y_mid - height / 2 - (0.32 if lowered else 0.08),
                    snap.out_shapes[indices[-1]].replace(" ", ""), ha="center", va="top", fontsize=6,
                    color=COLORS["secondaire"])
    ax.text((backbone_x0 + backbone_x1) / 2, y_mid + height / 2 + (0.5 if show_stage_titles else 0.15),
            f"EfficientNetB0 pré-entraîné sur ImageNet ({len(snap.names)} couches)", ha="center",
            va="bottom", fontsize=8.5, weight="bold")

    # Tête.
    x = backbone_x1 + 0.3
    _arrow(ax, (backbone_x1 + 0.04, y_mid), (x - 0.02, y_mid), COLORS["secondaire"])
    head_x0 = x
    for layer in snap.head:
        if layer["kind"] == "GlobalAveragePooling2D":
            x = _op_box(ax, x, y_mid, 0.8, 0.9, "Global\nAvg Pool", fontsize=7)
        elif layer["kind"] == "Dropout":
            x = _op_box(ax, x, y_mid, 0.75, 0.9, f"Dropout\n{layer['rate']:.0%}".replace("%", " %"), fontsize=7)
        elif layer["kind"] == "Dense":
            color = COLORS["entrainable"] if layer["trainable"] else COLORS["gelee"]
            x = _op_box(ax, x, y_mid, 0.95, 1.2, f"Dense {layer['units']}\nsoftmax", color=color, fontsize=7)
        else:
            x = _op_box(ax, x, y_mid, 0.8, 0.9, layer["kind"], fontsize=7)
        x += 0.22
        if layer is not snap.head[-1]:
            _arrow(ax, (x - 0.22, y_mid), (x - 0.02, y_mid), COLORS["secondaire"])
    x -= 0.22
    ax.text((head_x0 + x) / 2, y_mid + height / 2 + (0.5 if show_stage_titles else 0.15), "Tête (nouvelle)",
            ha="center", va="bottom", fontsize=8.5, weight="bold")

    # Jusqu'où l'erreur met à jour des poids.
    trainable_idx = [i for i, s in enumerate(snap.states) if s == "entrainable"]
    if trainable_idx:
        stop_x = backbone_x0
        for stage, x0, x1, indices in stage_bounds:
            if trainable_idx[0] in indices:
                stop_x = x0 + indices.index(trainable_idx[0]) * layer_width
        reach = f"jusqu'à {snap.names[trainable_idx[0]]} (fin du backbone)"
    else:
        stop_x = head_x0
        reach = "s'arrête à la tête : le backbone n'est pas modifié"
    y_grad = y_mid - height / 2 - 0.75
    _arrow(ax, (x, y_grad), (stop_x, y_grad), COLORS["gradient"], lw=1.6, ls="--")
    ax.plot([stop_x, stop_x], [y_grad - 0.15, y_grad + 0.15], color=COLORS["gradient"], lw=2)
    ax.text(x, y_grad - 0.2, f"mise à jour des poids par rétropropagation {reach}", ha="right", va="top",
            fontsize=7.5, color=COLORS["gradient"])

    # Légende de ligne à gauche.
    ax.text(-0.25, y_mid + 0.35, snap.title, ha="right", va="center", fontsize=10, weight="bold")
    share = snap.params_trainable / snap.params_total
    ax.text(-0.25, y_mid - 0.25,
            f"taux d'apprentissage {snap.learning_rate:.0e}\n{_fmt_int(snap.params_trainable)} param. entraînables"
            f"\nsur {_fmt_int(snap.params_total)} ({share:.1%})".replace(".", ","),
            ha="right", va="center", fontsize=8, color=COLORS["secondaire"])
    return x


def _state_legend(ax, states, loc="lower center", anchor=(0.5, -0.02), ncol=4):
    handles = [Patch(facecolor=COLORS[s], edgecolor="#333333", label=STATE_LABELS[s]) for s in states]
    handles.append(Patch(facecolor="white", edgecolor="#555555", linestyle="--", label="opération sans poids"))
    ax.legend(handles=handles, loc=loc, bbox_to_anchor=anchor, ncol=ncol, fontsize=8, frameon=False)


def draw_transfer_steps(*snapshots, show=True):
    """Une ligne par étape : on voit quelles couches apprennent et jusqu'où remonte la mise à jour."""
    row_gap = 3.3
    fig, ax = plt.subplots(figsize=(17, 1.2 + 2.6 * len(snapshots)))
    x_max = 0
    for row, snap in enumerate(snapshots):
        y_mid = (len(snapshots) - 1 - row) * row_gap
        x_max = max(x_max, _draw_snapshot_row(ax, snap, y_mid, show_stage_titles=True))
    used = [s for s in STATE_LABELS if any(s in snap.states for snap in snapshots)
            or (s == "entrainable" and any(layer["trainable"] for snap in snapshots for layer in snap.head))]
    _state_legend(ax, used, anchor=(0.5, 0.0), ncol=3)
    ax.set_xlim(-3.6, x_max + 0.2)
    ax.set_ylim(-2.4, (len(snapshots) - 1) * row_gap + 1.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Transfer learning : une bande verticale = une couche du backbone", fontsize=11, loc="left")
    fig.tight_layout()
    if show:
        plt.show()
        return None
    return fig


def draw_unfrozen_zoom(snapshot: BackboneSnapshot, last=30, context=6, show=True):
    """Détail des dernières couches : nom, type d'état et frontière de la fenêtre dégelée."""
    n = len(snapshot.names)
    start = max(0, n - last - context)
    indices = list(range(start, n))
    fig, ax = plt.subplots(figsize=(17, 6.4))
    width, height = 1.0, 1.4
    for position, index in enumerate(indices):
        state = snapshot.states[index]
        ax.add_patch(Rectangle((position * width, 0), width * 0.92, height, facecolor=COLORS[state],
                               edgecolor="#333333", lw=0.6))
        ax.text(position * width + 0.46, -0.12, snapshot.names[index], rotation=90, ha="center", va="top",
                fontsize=7.5, color=COLORS["texte"] if state != "sans_poids" else COLORS["secondaire"])

    # Fenêtre des `last` dernières couches.
    x0 = (n - last - start) * width - 0.04
    x1 = len(indices) * width - 0.04
    ax.plot([x0, x0, x1, x1], [height + 0.55, height + 0.75, height + 0.75, height + 0.55], color="#333333", lw=1)
    window = snapshot.states[n - last:]
    counts = {state: window.count(state) for state in STATE_LABELS}
    trainable_flag = sum(snapshot.flags[n - last:])
    ax.text((x0 + x1) / 2, height + 0.85,
            f"backbone.layers[-{last}:] dégelées par unfreeze_last_layers → {trainable_flag} couches "
            f"marquées trainable, dont {counts['entrainable']} seulement ont des poids ; "
            f"{counts['bn_gelee']} BatchNorm restent gelées", ha="center", va="bottom", fontsize=8.5)
    ax.text(x0 / 2, height + 0.85, "toujours gelées", ha="center", va="bottom", fontsize=8.5,
            color=COLORS["secondaire"])

    # Séparateurs entre sous-blocs (block6d, block7a, top…).
    previous = None
    for position, index in enumerate(indices):
        block = re.match(r"(block\d+[a-z]|top|stem)", snapshot.names[index])
        block = block.group(1) if block else snapshot.names[index]
        if block != previous:
            if previous is not None:
                ax.plot([position * width - 0.04] * 2, [-0.05, height + 0.45], color="#333333", lw=1.4)
            ax.text(position * width + 0.05, height + 0.1, block, ha="left", va="bottom", fontsize=8,
                    weight="bold")
            previous = block

    _state_legend(ax, list(STATE_LABELS), anchor=(0.5, -0.03), ncol=2)
    ax.set_xlim(-0.3, len(indices) * width + 0.2)
    ax.set_ylim(-4.3, height + 1.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{snapshot.title} — zoom sur les {len(indices)} dernières couches du backbone",
                 fontsize=11, loc="left")
    fig.tight_layout()
    if show:
        plt.show()
        return None
    return fig
