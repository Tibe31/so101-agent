"""Backend simulato: stessa interfaccia che avra' quello reale (LeRobot)."""
import threading, time
import numpy as np
import mujoco
from .scene import build_model, JOINTS, domino_poses, BOX_CENTER, letter_layout, LETTER_HALF

ARM = JOINTS[:5]            # giunti del braccio (la pinza e' a parte)
GRIPPER_OPEN, GRIPPER_CLOSED = 1.2, 0.0
GRIPPER_PREGRASP = 0.55     # apertura ~5.5 cm: lascia ~1.2 cm per lato su un cubo da 3 cm
# Punto di presa (TCP) nel frame del site `gripperframe`: x = lungo la pinza (verso la punta),
# z = asse di chiusura delle ganasce. Misurato dalle mesh: ganascia fissa a z=-0.3 cm,
# mobile a z~+5.2 cm con apertura 0.55 rad -> centro a z~+2.4 cm; 0.5 cm sopra la punta.
TCP_LOCAL = np.array([-0.005, 0.0, 0.024])


# Limiti di sicurezza sul punto di presa (m, frame robot): vale per qualunque chiamante.
FRAME_DT = 0.04          # un frame di stream ogni 40 ms di simulazione = 25 fps
PITCH_MAX = 1.7              # rad: poco oltre l'orizzontale (pi/2)
WORKSPACE = dict(x=(0.10, 0.38), y=(-0.30, 0.30), z=(0.005, 0.30))


class Stopped(RuntimeError):
    """Sollevata quando l'operatore preme STOP durante un movimento."""


class SimRobot:
    def __init__(self, width=640, height=480, scene="pick", n_dominoes=6):
        self.scene, self.n_dominoes = scene, n_dominoes
        self.m = build_model(scene, n_dominoes)
        self.d = mujoco.MjData(self.m)
        self.w, self.h = width, height
        self.stop_event = threading.Event()
        self.frame_hook = None          # callable() chiamata ~20 volte/s durante i movimenti
        self.realtime = 1.0             # 1.0 = velocita' reale; 0 = il piu' veloce possibile
        self.renderer = mujoco.Renderer(self.m, height, width)               # qualita' piena (agente)
        self.stream_renderer = mujoco.Renderer(self.m, 360, 480)             # leggero (UI)
        self.site = self.m.site("gripperframe").id
        self.arm_qadr = [self.m.joint(n).qposadr[0] for n in ARM]
        self.arm_dof = [self.m.joint(n).dofadr[0] for n in ARM]
        self.arm_act = [self.m.actuator(n).id for n in ARM]
        self.grip_act = self.m.actuator("gripper").id
        self.lo = np.array([self.m.jnt_range[self.m.joint(n).id][0] for n in ARM])
        self.hi = np.array([self.m.jnt_range[self.m.joint(n).id][1] for n in ARM])
        self._approach_local = self._find_approach_axis()
        self.go_home(teleport=True)
        self.letters = []                # [(lettera, colore)] per ogni cubetto (scena letters)
        if scene == "letters":
            self.shuffle()

    # ---------- percezione ----------
    def frame(self, camera="front"):
        self.renderer.update_scene(self.d, camera=camera)
        return self.renderer.render().copy()

    def stream_frame(self, camera="front"):
        """Frame per la UI: stessa scena ma senza ombre e riflessi (3x piu' veloce da renderizzare)."""
        r = self.stream_renderer
        r.update_scene(self.d, camera=camera)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        return r.render()

    def pixel_to_table(self, u, v, z=0.0, camera="front"):
        """Pixel (u,v) della camera fissa -> (x,y,z) nel mondo, sul piano z."""
        cid = self.m.camera(camera).id
        R = self.d.cam_xmat[cid].reshape(3, 3)
        pos = self.d.cam_xpos[cid]
        f = 0.5 * self.h / np.tan(np.radians(self.m.cam_fovy[cid]) / 2)
        ray_cam = np.array([(u - self.w / 2) / f, -(v - self.h / 2) / f, -1.0])
        ray = R @ ray_cam
        t = (z - pos[2]) / ray[2]
        return pos + t * ray

    def tcp(self):
        """Punto di presa nel mondo (tra le ganasce)."""
        return self.d.site_xpos[self.site] + self.d.site_xmat[self.site].reshape(3, 3) @ TCP_LOCAL

    def gripper_pos(self):
        return self.tcp().copy()

    def block_pos(self):
        return self.d.body("block").xpos.copy()

    # ---------- cinematica ----------
    def _find_approach_axis(self):
        """Asse locale del site che punta lungo la pinza (dal polso alla punta)."""
        mujoco.mj_forward(self.m, self.d)
        wrist = self.d.body("gripper").xpos
        v = self.d.site_xpos[self.site] - wrist
        v /= np.linalg.norm(v)
        local = self.d.site_xmat[self.site].reshape(3, 3).T @ v
        return local

    def _approach_world(self):
        return self.d.site_xmat[self.site].reshape(3, 3) @ self._approach_local

    def ik(self, target, pitch=0.0, roll=0.0, iters=300):
        """IK: posizione esatta del punto di presa + inclinazione della pinza + roll del polso. Ritorna q (5,).

        pitch: angolo tra l'asse della pinza e la verticale verso il basso (0 = verticale, pi/2 = orizzontale
        verso l'esterno); l'inclinazione sta nel piano verticale del braccio. roll: giunto wrist_roll (rad).
        Il roll e' fissato; pan, lift, elbow e wrist_flex risolvono posizione + pitch. Se il pitch richiesto non e'
        raggiungibile prova pesi di orientamento decrescenti, privilegiando la posizione.
        """
        phi = np.arctan2(target[1], target[0])
        cur = np.array([self.d.qpos[a] for a in self.arm_qadr])
        # continuazione sul pitch: per cambi grandi di inclinazione la soluzione diretta cade in minimi locali,
        # quindi si risolve per passi (~0.4 rad), ognuno con partenza dalla soluzione precedente
        p0 = self.orientation()[0]
        n = max(1, int(np.ceil(abs(pitch - p0) / 0.4)))
        q = cur
        for k in range(1, n + 1):
            pk = p0 + (pitch - p0) * k / n
            want = np.array([np.sin(pk) * np.cos(phi), np.sin(pk) * np.sin(phi), -np.cos(pk)])
            seeds = [q, np.array([-phi, -0.3, 1.0, 0.5, roll])]          # soluzione precedente, poi una di riserva
            best = None
            for q0 in seeds:
                for w in (0.3, 0.1, 0.03, 0.0):
                    qq, err = self._ik_once(target, q0, w, iters, want, roll)
                    if best is None or err < best[1] - 1e-9:
                        best = (qq, err)
                    if err < 1e-3:
                        break
                if best[1] < 1e-3:
                    break
            q = best[0]
        self.last_ik_error = best[1]
        return q

    def _ik_once(self, target, q, w, iters, want, roll):
        q = q.copy(); q[4] = roll
        saved = self.d.qpos.copy()
        dofs = self.arm_dof[:4]                       # wrist_roll resta fisso
        for _ in range(iters):
            for a, x in zip(self.arm_qadr, q):
                self.d.qpos[a] = x
            mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
            err_p = target - self.tcp()
            jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
            mujoco.mj_jac(self.m, self.d, jp, jr, self.tcp(), self.m.site_bodyid[self.site])
            J = jp[:, dofs]; e = err_p
            if w > 0:
                err_o = np.cross(self._approach_world(), want)   # rotazione che allinea l'asse a `want`
                J = np.vstack([J, w * jr[:, dofs]]); e = np.concatenate([err_p, w * err_o])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(e)), e)
            q[:4] = np.clip(q[:4] + 0.5 * dq, self.lo[:4], self.hi[:4])
            if np.linalg.norm(err_p) < 1e-4:
                break
        for a, x in zip(self.arm_qadr, q):
            self.d.qpos[a] = x
        mujoco.mj_kinematics(self.m, self.d)
        err = float(np.linalg.norm(target - self.tcp()))
        self.d.qpos[:] = saved
        mujoco.mj_forward(self.m, self.d)
        return q, err

    def orientation(self):
        """(pitch, roll) attuali in rad: pitch = angolo dell'asse della pinza dalla verticale verso il basso."""
        ax = self._approach_world()
        return float(np.arccos(np.clip(-ax[2], -1, 1))), float(self.d.qpos[self.arm_qadr[4]])

    # ---------- azione ----------
    def _run(self, seconds, ctrl_fn=None):
        """Avanza la fisica di `seconds`. ctrl_fn(t) imposta i comandi a OGNI passo (movimento continuo).
        Ogni FRAME_DT pubblica un frame e, se realtime, aspetta il tempo reale; se il render rallenta
        oltre un frame di ritardo, salta il frame invece di accumulare lag."""
        dt = self.m.opt.timestep
        n, every = int(round(seconds / dt)), int(round(FRAME_DT / dt))
        t0 = time.perf_counter()
        for i in range(n):
            if ctrl_fn is not None:
                ctrl_fn(i * dt)
            if i % every == 0:
                late = 0.0
                if self.realtime:
                    lag = i * dt / self.realtime - (time.perf_counter() - t0)
                    if lag > 0:
                        time.sleep(lag)
                    else:
                        late = -lag
                if self.frame_hook and late < FRAME_DT:
                    self.frame_hook()
            if i % 25 == 0 and self.stop_event.is_set():
                # congela il bersaglio alla posa attuale: il robot si ferma dov'e'
                for a, qa in zip(self.arm_act, self.arm_qadr):
                    self.d.ctrl[a] = self.d.qpos[qa]
                raise Stopped("STOP premuto dall'operatore")
            mujoco.mj_step(self.m, self.d)

    @staticmethod
    def _minjerk(u):
        u = min(max(u, 0.0), 1.0)
        return u * u * u * (10 + u * (-15 + 6 * u))          # 0 -> 1, velocita' e accelerazione nulle agli estremi

    def _move_joints(self, q1, seconds=None):
        q0 = np.array([self.d.ctrl[a] for a in self.arm_act])
        if seconds is None:                                     # durata proporzionale alla distanza
            seconds = float(np.clip(0.5 + np.max(np.abs(q1 - q0)) / 0.8, 0.7, 3.0))

        def ctrl(t):
            q = q0 + (q1 - q0) * self._minjerk(t / seconds)
            for a, v in zip(self.arm_act, q):
                self.d.ctrl[a] = v
        self._run(seconds, ctrl)

    def move_to(self, x, y, z, pitch=0.0, roll=0.0, seconds=None):
        """Porta il punto di presa in (x,y,z) [m] con la pinza inclinata di `pitch` e polso ruotato di `roll` [rad].
        Ritorna l'errore di posizione finale [m]."""
        for name, v in zip("xyz", (x, y, z)):
            lo, hi = WORKSPACE[name]
            if not lo <= v <= hi:
                raise ValueError(f"{name}={v:.3f} fuori dal workspace consentito [{lo}, {hi}] m")
        if not 0.0 <= pitch <= PITCH_MAX:
            raise ValueError(f"pitch={pitch:.2f} fuori dai limiti [0, {PITCH_MAX}] rad")
        if not self.lo[4] <= roll <= self.hi[4]:
            raise ValueError(f"roll={roll:.2f} fuori dai limiti [{self.lo[4]:.2f}, {self.hi[4]:.2f}] rad")
        target = np.array([x, y, z], float)
        q1 = self.ik(target, pitch, roll)
        self._move_joints(q1, seconds)
        self._run(0.3)
        return float(np.linalg.norm(self.gripper_pos() - target))

    def gripper(self, open_, seconds=0.8):
        """open_: True = tutto aperto, False = chiuso, oppure un angolo in rad."""
        if isinstance(open_, bool):
            open_ = GRIPPER_OPEN if open_ else GRIPPER_CLOSED
        g0 = float(self.d.ctrl[self.grip_act])
        ramp = min(0.5, seconds)

        def ctrl(t):
            self.d.ctrl[self.grip_act] = g0 + (open_ - g0) * self._minjerk(t / ramp)
        self._run(seconds, ctrl)

    HOME_TCP = (0.2, 0.0, 0.15)     # posa di riposo: pinza in alto davanti al robot, verso il basso

    def go_home(self, teleport=False):
        """Riporta il braccio a casa con un movimento continuo (teleport=True solo all'avvio)."""
        q = self.ik(np.array(self.HOME_TCP))
        if teleport:
            self.d.qpos[self.m.joint("gripper").qposadr[0]] = GRIPPER_OPEN
            self.d.ctrl[self.grip_act] = GRIPPER_OPEN
            for qa, i, v in zip(self.arm_qadr, self.arm_act, q):
                self.d.qpos[qa] = v; self.d.ctrl[i] = v
            mujoco.mj_forward(self.m, self.d)
            self._run(0.5)
            return
        self._move_joints(q)
        self.gripper(GRIPPER_OPEN, 0.6)

    # ---------- solo simulazione ----------
    def _set_free(self, body_name, pos, quat):
        adr = self.m.jnt_qposadr[self.m.body(body_name).jntadr[0]]
        self.d.qpos[adr:adr + 7] = list(pos) + list(quat)
        self.d.qvel[self.m.jnt_dofadr[self.m.body(body_name).jntadr[0]]:][:6] = 0

    def shuffle(self, rng=None):
        """Riposiziona gli oggetti a caso sul tavolo (solo simulazione)."""
        rng = rng or np.random.default_rng()
        if self.scene == "domino":                       # fila in piedi, posizione e rotazione casuali
            poses = domino_poses(self.n_dominoes, rng.uniform(0.21, 0.29), rng.uniform(-0.05, 0.05), rng.uniform(-0.3, 0.3))
            for i, (pos, quat) in enumerate(poses):
                self._set_free(f"domino{i}", pos, quat)
        elif self.scene == "letters":                    # lettere distinte, colori e posizioni casuali
            self.letters = []
            for i, (ch, cname, x, y, yaw) in enumerate(letter_layout(self.n_dominoes, rng)):
                self._set_free(f"letter{i}", [x, y, LETTER_HALF + 0.0005], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
                self.m.geom_matid[self.m.geom(f"letter{i}_geom").id] = self.m.material(f"mat_{ch}_{cname}").id
                self.letters.append((ch, cname))
        else:
            self._set_free("block", [rng.uniform(0.17, 0.32), rng.uniform(-0.02, 0.15), 0.015], [1, 0, 0, 0])
        mujoco.mj_forward(self.m, self.d)

    def letter_positions(self):
        """Verita' di simulazione (non per l'agente): [(lettera, colore, x, y, z)] di ogni cubetto."""
        return [(ch, c, *self.d.body(f"letter{i}").xpos) for i, (ch, c) in enumerate(self.letters)]

    def fallen_dominoes(self):
        """Quanti domino sono caduti (asse z inclinato oltre 60 gradi). Verita' di simulazione, non per l'agente."""
        z = [self.d.body(f"domino{i}").xmat.reshape(3, 3)[2, 2] for i in range(self.n_dominoes)]
        return int(sum(1 for c in z if c < 0.5))

    def scene_info(self):
        """Stato dell'esperimento a colpo d'occhio (verita' di simulazione, mostrata nella UI)."""
        if self.scene == "letters":                      # da sinistra a destra come li vede la camera front (y crescente)
            items = sorted(self.letter_positions(), key=lambda t: t[3])
            return " ".join(f"{ch}:{c}@y{y:+.2f}" for ch, c, x, y, z in items)
        if self.scene == "domino":
            return f"domino caduti {self.fallen_dominoes()}/{self.n_dominoes}"
        b, (cx, cy) = self.block_pos(), BOX_CENTER
        return "blocco nel box" if abs(b[0] - cx) < 0.06 and abs(b[1] - cy) < 0.06 and b[2] < 0.05 else "blocco fuori dal box"
