"""Backend simulato: stessa interfaccia che avra' quello reale (LeRobot)."""
import numpy as np
import mujoco
from .scene import build_model, JOINTS

ARM = JOINTS[:5]            # giunti del braccio (la pinza e' a parte)
GRIPPER_OPEN, GRIPPER_CLOSED = 1.2, 0.0
GRIPPER_PREGRASP = 0.55     # apertura ~5.5 cm: lascia ~1.2 cm per lato su un cubo da 3 cm
# Punto di presa (TCP) nel frame del site `gripperframe`: x = lungo la pinza (verso la punta),
# z = asse di chiusura delle ganasce. Misurato dalle mesh: ganascia fissa a z=-0.3 cm,
# mobile a z~+5.2 cm con apertura 0.55 rad -> centro a z~+2.4 cm; 0.5 cm sopra la punta.
TCP_LOCAL = np.array([-0.005, 0.0, 0.024])


class SimRobot:
    def __init__(self, width=640, height=480):
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        self.w, self.h = width, height
        self.renderer = mujoco.Renderer(self.m, height, width)
        self.site = self.m.site("gripperframe").id
        self.arm_qadr = [self.m.joint(n).qposadr[0] for n in ARM]
        self.arm_dof = [self.m.joint(n).dofadr[0] for n in ARM]
        self.arm_act = [self.m.actuator(n).id for n in ARM]
        self.grip_act = self.m.actuator("gripper").id
        self.lo = np.array([self.m.jnt_range[self.m.joint(n).id][0] for n in ARM])
        self.hi = np.array([self.m.jnt_range[self.m.joint(n).id][1] for n in ARM])
        self._approach_local = self._find_approach_axis()
        self.go_home()

    # ---------- percezione ----------
    def frame(self, camera="front"):
        self.renderer.update_scene(self.d, camera=camera)
        return self.renderer.render().copy()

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

    def ik(self, target, down=True, iters=300):
        """IK: posizione esatta + pinza il piu' verticale possibile. Ritorna q (5,).

        Prova pesi di orientamento decrescenti: a certe quote il wrist_flex
        arriva a fine corsa e la verticalita' perfetta non e' raggiungibile.
        """
        q0 = np.array([self.d.qpos[a] for a in self.arm_qadr])
        best = None
        for w in ((0.3, 0.1, 0.03, 0.0) if down else (0.0,)):
            q, err = self._ik_once(target, q0, w, iters)
            if best is None or err < best[1] - 1e-9:
                best = (q, err)
            if err < 1e-3:
                break
        self.last_ik_error = best[1]
        return best[0]

    def _ik_once(self, target, q, w, iters):
        q = q.copy()
        saved = self.d.qpos.copy()
        want = np.array([0, 0, -1.0])
        for _ in range(iters):
            for a, x in zip(self.arm_qadr, q):
                self.d.qpos[a] = x
            mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
            err_p = target - self.tcp()
            jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
            mujoco.mj_jac(self.m, self.d, jp, jr, self.tcp(), self.m.site_bodyid[self.site])
            J = jp[:, self.arm_dof]; e = err_p
            if w > 0:
                ax = self._approach_world()
                err_o = np.cross(ax, want)          # vettore di rotazione che allinea ax a want
                J = np.vstack([J, w * jr[:, self.arm_dof]]); e = np.concatenate([err_p, w * err_o])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(e)), e)
            q = np.clip(q + 0.5 * dq, self.lo, self.hi)
            if np.linalg.norm(err_p) < 1e-4:
                break
        for a, x in zip(self.arm_qadr, q):
            self.d.qpos[a] = x
        mujoco.mj_kinematics(self.m, self.d)
        err = float(np.linalg.norm(target - self.tcp()))
        self.d.qpos[:] = saved
        mujoco.mj_forward(self.m, self.d)
        return q, err

    # ---------- azione ----------
    def _run(self, seconds):
        for _ in range(int(seconds / self.m.opt.timestep)):
            mujoco.mj_step(self.m, self.d)

    def move_to(self, x, y, z, down=True, seconds=1.5):
        """Porta la punta della pinza in (x,y,z) [m]. Ritorna l'errore finale [m]."""
        target = np.array([x, y, z], float)
        q1 = self.ik(target, down)
        q0 = np.array([self.d.ctrl[a] for a in self.arm_act])
        steps = 30
        for i in range(1, steps + 1):
            for a, v in zip(self.arm_act, q0 + (q1 - q0) * i / steps):
                self.d.ctrl[a] = v
            self._run(seconds / steps)
        self._run(0.3)
        return float(np.linalg.norm(self.gripper_pos() - target))

    def gripper(self, open_, seconds=0.8):
        """open_: True = tutto aperto, False = chiuso, oppure un angolo in rad."""
        if isinstance(open_, bool):
            open_ = GRIPPER_OPEN if open_ else GRIPPER_CLOSED
        self.d.ctrl[self.grip_act] = open_
        self._run(seconds)

    def go_home(self):
        self.d.ctrl[self.grip_act] = GRIPPER_OPEN
        self.d.qpos[self.m.joint("gripper").qposadr[0]] = GRIPPER_OPEN
        # posa di riposo: pinza in alto davanti al robot, verso il basso
        q = self.ik(np.array([0.2, 0.0, 0.15]))
        for a, i, v in zip(self.arm_qadr, self.arm_act, q):
            self.d.qpos[a] = v; self.d.ctrl[i] = v
        mujoco.mj_forward(self.m, self.d)
        self._run(0.5)
