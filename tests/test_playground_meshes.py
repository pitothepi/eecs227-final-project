"""Arm meshes and poses for the browser, read from the MJCF and STL files (so101play/meshes.py).

The drawing code doesn't use MuJoCo (so it runs on native Windows), so these tests check it
against MuJoCo: same geoms, and each one in the same place at random poses.
"""

import mujoco
import numpy as np

from so101ik.kinematics import quat_to_matrix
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

#: How many random poses the MuJoCo comparison checks.
N_POSES = 5


def mujoco_visible_mesh_geoms(model: mujoco.MjModel) -> list[int]:
    """MuJoCo's ids of the geoms the playground draws (visible groups, meshes), in XML order."""
    return [
        g for g in range(model.ngeom)
        if model.geom_group[g] in VISIBLE_GROUPS and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
    ]


def test_arm_meshes_are_the_visual_geoms():
    """One mesh per visible, non-plane geom: the SO-101's 17 visual meshes, the same ones MuJoCo shows."""
    meshes = visual_geom_meshes()

    assert len(meshes) == 17 == len(mujoco_visible_mesh_geoms(shared_model()))
    assert [mesh.geom_id for mesh in meshes] == list(range(17))


def test_arm_mesh_arrays_are_valid():
    """Each mesh has (V, 3) float32 vertices and (F, 3) int32 faces with indices in range."""
    for mesh in visual_geom_meshes():
        assert mesh.vertices.ndim == 2 and mesh.vertices.shape[1] == 3
        assert mesh.vertices.dtype == np.float32
        assert mesh.faces.ndim == 2 and mesh.faces.shape[1] == 3
        assert mesh.faces.dtype == np.int32
        assert 0 <= mesh.faces.min() and mesh.faces.max() < len(mesh.vertices)


def test_arm_mesh_colors_come_from_materials():
    """A mesh's colour is its material's RGB scaled to 0..255 (first geom: rgba 1 0.82 0.12)."""
    np.testing.assert_array_equal(visual_geom_meshes()[0].color, [255, 209, 31])


def test_primitives_become_meshes_of_the_right_size(tmp_path):
    """Box, sphere, capsule and cylinder get meshes with MuJoCo's sizes; planes and group 3 are skipped."""
    path = tmp_path / "prims.xml"
    path.write_text(PRIMITIVES_XML)
    meshes = {mesh.name: mesh for mesh in visual_geom_meshes(path)}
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


def world_box(vertices: np.ndarray, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Axis-aligned bounding box of vertices placed in the world: shape (2, 3), min then max, metres."""
    world = vertices @ rotation.T + position

    return np.array([world.min(axis=0), world.max(axis=0)])


def test_drawn_arm_matches_mujoco_at_random_poses():
    """At 5 random poses, every visual geom's world-frame bounding box matches MuJoCo's to 0.1 mm."""
    # Bounding boxes, not vertex by vertex: MuJoCo re-centres each mesh on its centre of mass
    # (and compensates in the geom pose), and may merge duplicate vertices differently.
    arm = SimArm()
    model, data = arm.model, arm.data
    meshes = visual_geom_meshes()
    ids = [mesh.geom_id for mesh in meshes]
    mujoco_ids = mujoco_visible_mesh_geoms(model)
    rng = np.random.default_rng(0)

    for _ in range(N_POSES):
        arm.reset(rng.uniform(arm.kin.q_lo, arm.kin.q_hi))
        positions, wxyzs = geom_poses(arm.read_q(), ids)

        for row, (mesh, g) in enumerate(zip(meshes, mujoco_ids)):
            ours = world_box(mesh.vertices, positions[row], quat_to_matrix(wxyzs[row]))

            mesh_id = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
            theirs = world_box(model.mesh_vert[start:start + count], data.geom_xpos[g],
                               data.geom_xmat[g].reshape(3, 3))

            np.testing.assert_allclose(ours, theirs, atol=1e-4)
