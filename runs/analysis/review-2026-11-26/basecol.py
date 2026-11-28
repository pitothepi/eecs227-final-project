"""Collision checker that also gives the arm's base collision geometry.

The vendored MJCF has only visual geoms on the ``base`` body, so the simulator lets the arm pass
through it. This builds a *copy* of the model (in the scratchpad) with the base's own visual meshes
added as collision geoms (MuJoCo collides their convex hulls, as it does for every other link),
and classifies contacts at a given joint pose. The project's physics is not touched.
"""

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

#: Contacts shallower than this (metres of overlap) are ignored as grazing.
MIN_DEPTH = 0.001


def build_checker(repo: Path, out_dir: Path) -> "Checker":
    """Write the modified model into out_dir and return a Checker for it."""
    src = repo / "assets" / "so101"
    robot = ET.parse(src / "so101_new_calib.xml")
    root = robot.getroot()
    root.find("compiler").set("meshdir", str(src / "assets"))
    base = root.find("worldbody").find("body[@name='base']")

    # Duplicate every visual geom of the base body as a collision geom.
    for geom in list(base.findall("geom")):
        twin = copy.deepcopy(geom)
        twin.set("class", "collision")
        twin.set("name", f"basecol_{twin.get('mesh')}_{len(list(base))}")
        base.append(twin)

    out_dir.mkdir(parents=True, exist_ok=True)
    robot.write(out_dir / "so101_basecol.xml")
    scene = (src / "scene.xml").read_text().replace("so101_new_calib.xml", "so101_basecol.xml")
    (out_dir / "scene.xml").write_text(scene)

    return Checker(mujoco.MjModel.from_xml_path(str(out_dir / "scene.xml")))


class Checker:
    """Classify contacts at a joint pose on the modified model."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.base = model.body("base").id
        self.shoulder = model.body("shoulder").id
        self.site = model.site("gripperframe").id

    def contacts(self, q: np.ndarray) -> dict:
        """Deepest overlap (m) per category at joints q: "base", "floor", "self"; 0 = none."""
        self.data.qpos[:] = 0.0
        self.data.qpos[:5] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        depth = {"base": 0.0, "floor": 0.0, "self": 0.0}

        for i in range(self.data.ncon):
            c = self.data.contact[i]
            a = int(self.model.geom_bodyid[c.geom1])
            b = int(self.model.geom_bodyid[c.geom2])
            bodies = {a, b}
            overlap = -float(c.dist)

            if overlap < MIN_DEPTH:
                continue

            if bodies == {0, self.base}:
                continue  # the base standing on the floor

            if bodies == {self.base, self.shoulder}:
                continue  # the pan joint's own parts overlap in every pose

            if 0 in bodies:
                kind = "floor"
            elif self.base in bodies:
                kind = "base"
            else:
                kind = "self"

            depth[kind] = max(depth[kind], overlap)

        return depth
