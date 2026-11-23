"""Arm meshes and poses read from the MuJoCo model for the browser (so101play/meshes.py)."""

import mujoco
import numpy as np

from so101ik.kinematics import HOME_Q, quat_to_matrix
from so101ik.sim import SimArm, shared_model
from so101play.meshes import VISIBLE_GROUPS, geom_poses, visual_geom_meshes

#: A tiny model with one of each primitive the playground can draw, plus a floor plane.
PRIMITIVES_XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <geom name="box" type="box" size="0.1 0.2 0.3" rgba="1 0 0 1"/>
    <geom name="ball" type="sphere" size="0.05" pos="1 0 0"/>
    <geom name="pill" type="capsule" size="0.05 0.1" pos="2 0 0"/>
    <geom name="can" type="cylinder" size="0.05 0.1" pos="3 0 0"/>
    <geom name="hidden" type="box" size="0.1 0.1 0.1" group="3"/>
  </worldbody>
</mujoco>
"""


def test_arm_meshes_are_the_visual_geoms():
    """One mesh per visible, non-plane geom: the SO-101's 17 visual meshes, no collision copies."""
    model = shared_model()
    meshes = visual_geom_meshes(model)
    assert len(meshes) == 17  # 4 on the fixed base + 13 on the moving links

    for mesh in meshes:
        assert model.geom_group[mesh.geom_id] in VISIBLE_GROUPS
        assert model.geom_type[mesh.geom_id] == mujoco.mjtGeom.mjGEOM_MESH


def test_arm_mesh_arrays_match_the_model():
    """Each mesh has the model's vertex and face counts, shapes (V, 3) and (F, 3), valid indices."""
    model = shared_model()

    for mesh in visual_geom_meshes(model):
        mesh_id = model.geom_dataid[mesh.geom_id]
        assert mesh.vertices.shape == (model.mesh_vertnum[mesh_id], 3)
        assert mesh.faces.shape == (model.mesh_facenum[mesh_id], 3)
        assert mesh.faces.min() >= 0
        assert mesh.faces.max() < len(mesh.vertices)


def test_arm_mesh_colors_come_from_materials():
    """A mesh's colour is its material's RGB, scaled to 0..255."""
    model = shared_model()
    mesh = visual_geom_meshes(model)[0]
    expected = np.round(255 * model.mat_rgba[model.geom_matid[mesh.geom_id], :3])
    np.testing.assert_array_equal(mesh.color, expected)


def test_primitives_become_meshes_of_the_right_size():
    """Box, sphere, capsule and cylinder get meshes with MuJoCo's sizes; planes and group 3 are skipped."""
    model = mujoco.MjModel.from_xml_string(PRIMITIVES_XML)
    meshes = {model.geom(mesh.geom_id).name: mesh for mesh in visual_geom_meshes(model)}
    assert set(meshes) == {"box", "ball", "pill", "can"}

    expected_half_extents = {
        "box": [0.1, 0.2, 0.3],
        "ball": [0.05, 0.05, 0.05],
        "pill": [0.05, 0.05, 0.15],  # half-length 0.1 plus the 0.05 end cap
        "can": [0.05, 0.05, 0.1],
    }

    for name, half in expected_half_extents.items():
        np.testing.assert_allclose(meshes[name].vertices.max(axis=0), half, atol=1e-3)
        np.testing.assert_allclose(meshes[name].vertices.min(axis=0), -np.array(half), atol=1e-3)

    np.testing.assert_array_equal(meshes["box"].color, [255, 0, 0])


def test_geom_poses_match_mujoco():
    """geom_poses returns MuJoCo's geom positions and the quaternions of its geom rotations."""
    arm = SimArm(q0=HOME_Q)
    ids = [mesh.geom_id for mesh in visual_geom_meshes(arm.model)]
    positions, wxyzs = geom_poses(arm.data, ids)
    assert positions.shape == (len(ids), 3)
    assert wxyzs.shape == (len(ids), 4)

    for row, geom_id in enumerate(ids):
        np.testing.assert_allclose(positions[row], arm.data.geom_xpos[geom_id])
        rotation = arm.data.geom_xmat[geom_id].reshape(3, 3)
        np.testing.assert_allclose(quat_to_matrix(wxyzs[row]), rotation, atol=1e-9)
