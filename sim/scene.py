"""Scena MuJoCo: SO-101 + tavolo + camere front/wrist, e a scelta:
  scene="pick"   blocchetto grigio + box aperto
  scene="domino" una fila di domino in piedi, colori alternati nero/bianco
  scene="letters" cubetti con una lettera stampata su ogni faccia, lettere/colori/posizioni casuali

Convenzioni: z su, il robot sta all'origine e la sua "fronte" e' +x.
Il pavimento (z=0) e' la superficie del tavolo.
"""
from pathlib import Path
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ROBOT_XML = ROOT / "assets/SO-ARM100/Simulation/SO101/so101_new_calib_camera.xml"

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
HOME = [0.0, -1.5, 1.5, 0.8, 0.0, 0.5]  # posa di riposo (rad)

BLOCK_SIZE = 0.015  # mezzo lato: cubo da 3 cm
BLOCK_POS = (0.25, 0.06, BLOCK_SIZE)
BOX_CENTER = (0.22, -0.15)

# Domino: mezze dimensioni (x = larghezza, y = spessore, z = altezza). La fila corre lungo y, quindi
# si rovesciano lungo y; passo < altezza, cosi' ognuno colpisce il successivo cadendo.
DOMINO_HALF = (0.015, 0.007, 0.03)          # 3 x 1.4 x 6 cm
DOMINO_PITCH = 0.035
DOMINO_ROW_CENTER = (0.25, 0.0)


def domino_poses(n, cx=DOMINO_ROW_CENTER[0], cy=DOMINO_ROW_CENTER[1], yaw=0.0):
    """Posizione (x,y,z) e quaternione di ogni domino in piedi; la fila e' ruotata di `yaw` attorno al centro."""
    c, sn = np.cos(yaw), np.sin(yaw)
    quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    out = []
    for i in range(n):
        t = (i - (n - 1) / 2) * DOMINO_PITCH
        out.append(([cx - t * sn, cy + t * c, DOMINO_HALF[2]], quat))
    return out


# Cubetti con lettere: 26 lettere x 4 colori sono materiali del modello, cosi' lettere e colori di ogni cubetto
# si cambiano a runtime (shuffle) senza ricompilare. La texture 2D e' ripetuta su tutte e 6 le facce.
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LETTER_COLORS = {"red": (205, 60, 60), "blue": (60, 105, 205), "green": (60, 165, 95), "yellow": (235, 195, 50)}
LETTER_HALF = 0.02                         # cubo da 4 cm
# Zona in cui la pinza puo' restare verticale fino a terra (misurato con l'IK): lontano dalla base il polso arriva a
# fine corsa e la pinza si inclina. Rettangolo + distanza massima dalla base.
LETTER_ZONE = dict(x=(0.16, 0.31), y=(-0.22, 0.22), rmax=0.335)
LETTER_MIN_DIST = 0.075                    # distanza minima tra i centri (spazio per le ganasce)


def letter_texture(ch, rgb, size=128):
    """Faccia del cubetto: sfondo colorato, bordo scuro, lettera grande nera al centro. Array RGB uint8."""
    import cv2
    img = np.full((size, size, 3), rgb, np.uint8)
    dark = tuple(int(c * 0.45) for c in rgb)
    cv2.rectangle(img, (0, 0), (size - 1, size - 1), dark, 6)
    font, thick = cv2.FONT_HERSHEY_DUPLEX, 7
    (tw, th), _ = cv2.getTextSize("H", font, 1.0, thick)
    scale = 0.62 * size / th
    (tw, th), base = cv2.getTextSize(ch, font, scale, thick)
    cv2.putText(img, ch, ((size - tw) // 2, (size + th) // 2), font, scale, (15, 15, 15), thick, cv2.LINE_AA)
    return img


def letter_layout(n, rng):
    """n cubetti: lettere distinte, colori a caso, posizioni senza sovrapposizioni. -> [(ch, colore, x, y, yaw)]"""
    chars = rng.choice(list(LETTERS), size=n, replace=False)
    colors = list(LETTER_COLORS)
    pts = []
    for _ in range(10000):
        p = (rng.uniform(*LETTER_ZONE["x"]), rng.uniform(*LETTER_ZONE["y"]))
        if np.hypot(*p) > LETTER_ZONE["rmax"]:
            continue
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) >= LETTER_MIN_DIST for q in pts):
            pts.append(p)
            if len(pts) == n:
                break
    if len(pts) < n:
        raise RuntimeError("zona troppo piccola per tanti cubetti")
    return [(str(c), colors[rng.integers(len(colors))], x, y, rng.uniform(-0.6, 0.6)) for c, (x, y) in zip(chars, pts)]


# Pad di collisione delle ganasce (box). Le mesh del modello hanno collisione a involucro
# convesso: quello della ganascia fissa riempie lo spazio di presa e il blocco non entra.
# Valori misurati dalle mesh (frame del body: "gripper" per la fissa, "moving_jaw..." per la mobile;
# quello mobile e' allineato alla ganascia chiusa a ~0.12 rad).
JAW_PADS = {
    "gripper": dict(pos=[-0.0154, -0.00022, -0.08363], quat=[0.70711, 0, 0.70711, 0],
                    size=[0.0205, 0.007, 0.0075]),
    "moving_jaw_so101_v1": dict(pos=[-0.00681, -0.05984, 0.01902],     # fino alla punta reale (+0.7 cm), come il pad fisso
                                quat=[-0.46912, 0.46912, -0.52908, 0.52908],
                                size=[0.0205, 0.006, 0.004]),
}


def _add_jaw_pads(spec):
    for body_name, pad in JAW_PADS.items():
        body = next(b for b in spec.bodies if b.name == body_name)
        for g in body.geoms:                       # spegni le collisioni a hull di questo body
            if g.contype or g.conaffinity:
                g.contype = 0; g.conaffinity = 0
        body.add_geom(name=f"pad_{body_name}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=pad["pos"], quat=pad["quat"], size=pad["size"],
                      friction=[1.5, 0.02, 0.002], solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2],
                      rgba=[1, 0, 0, 0.0])         # invisibile; mettere alpha>0 per debug


def build_spec(scene="pick", n_dominoes=6) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    _add_jaw_pads(spec)
    spec.option.timestep = 0.002
    w = spec.worldbody

    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.75, 0.82, 0.9], rgb2=[0.35, 0.4, 0.45], width=256, height=1536)

    # tavolo (piano z=0) con texture chiara, luci e skybox neutro
    w.add_light(pos=[0.3, 0, 1.5], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.8, 0.6, 0.01],
               rgba=[0.86, 0.80, 0.68, 1])

    if scene == "pick":
        # blocchetto grigio (corpo libero)
        b = w.add_body(name="block", pos=BLOCK_POS)
        b.add_freejoint()
        b.add_geom(name="block_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[BLOCK_SIZE] * 3, rgba=[0.5, 0.5, 0.5, 1], mass=0.03, friction=[1.5, 0.02, 0.002],
                   solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])

        # box aperto: fondo + 4 pareti (statico)
        cx, cy = BOX_CENTER
        half, wall, h = 0.07, 0.004, 0.03
        col = [0.2, 0.35, 0.7, 1]
        box = w.add_body(name="box", pos=[cx, cy, 0])
        box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[half, half, wall], pos=[0, 0, wall], rgba=col)
        for sx, sy, hx, hy in [(1, 0, wall, half), (-1, 0, wall, half), (0, 1, half, wall), (0, -1, half, wall)]:
            box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, h],
                         pos=[sx * half, sy * half, h], rgba=col)
    elif scene == "domino":
        for i, (pos, quat) in enumerate(domino_poses(n_dominoes)):
            body = w.add_body(name=f"domino{i}", pos=pos, quat=quat)
            body.add_freejoint()
            shade = 0.08 if i % 2 == 0 else 0.95            # nero / bianco alternati
            body.add_geom(name=f"domino{i}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(DOMINO_HALF),
                          rgba=[shade, shade, shade, 1], mass=0.015, friction=[0.8, 0.01, 0.001])

    elif scene == "letters":
        for ch in LETTERS:
            for cname, rgb in LETTER_COLORS.items():
                tex = spec.add_texture(name=f"tex_{ch}_{cname}", type=mujoco.mjtTexture.mjTEXTURE_2D,
                                       width=128, height=128, nchannel=3)
                tex.data = letter_texture(ch, rgb).tobytes()
                mat = spec.add_material(name=f"mat_{ch}_{cname}")
                mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"tex_{ch}_{cname}"
        for i, (ch, cname, x, y, yaw) in enumerate(letter_layout(n_dominoes, np.random.default_rng(0))):
            body = w.add_body(name=f"letter{i}", pos=[x, y, LETTER_HALF], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
            body.add_freejoint()
            body.add_geom(name=f"letter{i}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[LETTER_HALF] * 3,
                          material=f"mat_{ch}_{cname}", mass=0.04, friction=[1.5, 0.02, 0.002],
                          solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])

    # camera fissa davanti al robot, guarda verso -x
    w.add_camera(name="front", pos=[0.75, 0.0, 0.45], mode=mujoco.mjtCamLight.mjCAMLIGHT_FIXED,
                 fovy=60, xyaxes=[0, 1, 0, -0.55, 0, 0.83])
    return spec


def _set_home(m, d):
    for n, v in zip(JOINTS, HOME):
        d.qpos[m.joint(n).qposadr[0]] = v
        d.ctrl[m.actuator(n).id] = v
    mujoco.mj_forward(m, d)


def _wrist_camera_pose():
    """Il modello non ha una <camera>: la orientiamo noi verso la punta della pinza.

    Calcolata in posa HOME e poi fissata nel frame del body `wrist_camera`
    (rigida, come una camera montata sul polso). Ganasce in basso nell'immagine.
    """
    m = build_spec("empty").compile()
    d = mujoco.MjData(m)
    _set_home(m, d)
    c = d.body("wrist_camera").xpos.copy()
    R = d.body("wrist_camera").xmat.reshape(3, 3).copy()
    f = d.site("gripperframe").xpos - c
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 1.0, 0]); right /= np.linalg.norm(right)
    up = np.cross(right, f)
    # 3.5 cm in avanti per uscire dalla mesh del modulo camera
    return list(R.T @ f * 0.035), list(R.T @ right) + list(R.T @ up)


def build_model(scene="pick", n_dominoes=6):
    spec = build_spec(scene, n_dominoes)
    spec.visual.map.znear = 0.002
    pos, xyaxes = _wrist_camera_pose()
    cam_body = next(b for b in spec.bodies if b.name == "wrist_camera")
    cam_body.add_camera(name="wrist", pos=pos, fovy=75, xyaxes=xyaxes)
    return spec.compile()
