"""Smoke test: the vendored MuJoCo model loads and has what the rest of the code expects."""

import mujoco

from so101ik import SCENE_XML


def test_model_loads():
    """The scene loads, has 6 actuators (5 arm joints + gripper) and the gripperframe site."""
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    assert m.nu == 6
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe") >= 0
