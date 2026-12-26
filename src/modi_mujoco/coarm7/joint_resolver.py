"""Map driver vectors to MuJoCo arrays by name, including the EG2 linkage."""

import numpy as np


class JointResolver:
    """Driver order is left then right, each with J1..J7 and one EG2 angle."""

    def __init__(self, model):
        self._indices = {}
        for segment, prefix in (("left", "L"), ("right", "R")):
            names = [f"{prefix}_joint{i}" for i in range(1, 8)] + [f"{prefix}_4C2_r_1_joint"]
            ids = [model.joint(n).id for n in names]
            controls = np.array([model.actuator(n).id for n in names])
            if not np.array_equal(model.actuator_trnid[controls, 0], ids):
                raise ValueError(f"Invalid actuator mapping for {segment}")
            followers = [
                model.joint(f"{prefix}_4C2_{suffix}_joint").id
                for suffix in ("l_1", "l_3", "r_3", "l_2", "r_2")
            ]
            self._indices[segment] = (model.jnt_qposadr[ids], controls, model.jnt_qposadr[followers])
        self._indices["bimanual"] = tuple(
            np.concatenate(pair) for pair in zip(self._indices["left"], self._indices["right"])
        )

    def _lookup(self, segment):
        if segment not in self._indices:
            raise ValueError("Expected left, right or bimanual")
        return self._indices[segment]

    @staticmethod
    def _vector(values, size):
        array = np.asarray(values, dtype=float)
        if array.shape != (size,) or not np.isfinite(array).all():
            raise ValueError(f"Expected {size} finite values")
        return array

    def get_driver(self, qpos, segment="bimanual"):
        """Return measured arm angles and gripper angles in driver order."""
        return qpos[self._lookup(segment)[0]].copy()

    def set_qpos(self, qpos, values, segment="bimanual"):
        """Set initial angles including followers. Call mj_forward after resetting."""
        indices, _, followers = self._lookup(segment)
        angles = self._vector(values, indices.size)
        qpos[indices] = angles
        qpos[followers] = np.repeat(angles[7::8], 5)

    def set_ctrl(self, ctrl, values, segment="bimanual"):
        """Write rad or N m per scene. EG2 always uses rad."""
        _, indices, _ = self._lookup(segment)
        ctrl[indices] = self._vector(values, indices.size)
