"""The arm's 3D shape for the browser: triangle meshes read from the MuJoCo model.

MuJoCo already has everything needed to draw the robot. Each *geom* is a shape attached to a
body: a triangle mesh (``model.mesh_vert`` / ``model.mesh_face``) or a primitive (box, sphere,
...). After every physics step, ``data.geom_xpos`` / ``data.geom_xmat`` say where each geom is.
So the playground sends each geom's triangles to the browser once, then only moves them.

The SO-101 model has two copies of every part: a visual one (group 2) and a collision one
(group 3, the copy physics uses). We draw the groups MuJoCo's own viewer shows by default.

Read next: ``session.py``.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
import trimesh  # comes with viser; used only to build primitive shapes

from so101play.poses import matrix_to_wxyz

#: Geom groups to draw. MuJoCo's viewer shows 0-2 by default; the SO-101 puts its collision
#: copies in group 3, so drawing those too would double every part.
VISIBLE_GROUPS = (0, 1, 2)

#: Sphere smoothness (icosphere subdivisions). Higher = rounder, more triangles to send.
SPHERE_SUBDIVISIONS = 2


@dataclass
class GeomMesh:
    """One drawable geom.

    Attributes:
        geom_id: MuJoCo geom index (row of data.geom_xpos / geom_xmat).
        vertices: Vertex positions in the geom's own frame, shape (V, 3), metres, float32.
        faces: Triangles as vertex indices, shape (F, 3), int32.
        color: RGB colour, shape (3,), uint8.
    """

    geom_id: int
    vertices: np.ndarray
    faces: np.ndarray
    color: np.ndarray


def geom_color(model: mujoco.MjModel, geom_id: int) -> np.ndarray:
    """A geom's colour: its material's if it has one (as in the SO-101 model), else its own rgba.

    Args:
        model: The MuJoCo model.
        geom_id: Geom index.

    Returns:
        RGB, shape (3,), uint8.
    """
    material = model.geom_matid[geom_id]
    rgba = model.mat_rgba[material] if material >= 0 else model.geom_rgba[geom_id]

    return np.round(255 * rgba[:3]).astype(np.uint8)


def primitive_mesh(geom_type: int, size: np.ndarray) -> trimesh.Trimesh | None:
    """A triangle mesh for a MuJoCo primitive, centred in the geom frame like MuJoCo draws it.

    Args:
        geom_type: A ``mujoco.mjtGeom`` value.
        size: The geom's ``model.geom_size`` row, shape (3,), metres. Box: half-extents. Sphere:
            radius. Capsule and cylinder: radius and half-length along z. Ellipsoid: radii.

    Returns:
        The mesh, or None for types we don't draw (planes, height fields, ...).
    """
    kinds = mujoco.mjtGeom

    if geom_type == kinds.mjGEOM_BOX:
        return trimesh.creation.box(extents=2 * size)

    if geom_type == kinds.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(subdivisions=SPHERE_SUBDIVISIONS, radius=size[0])

    if geom_type == kinds.mjGEOM_ELLIPSOID:
        sphere = trimesh.creation.icosphere(subdivisions=SPHERE_SUBDIVISIONS, radius=1.0)
        sphere.apply_scale(size)
        return sphere

    if geom_type == kinds.mjGEOM_CAPSULE:
        return trimesh.creation.capsule(height=2 * size[1], radius=size[0])

    if geom_type == kinds.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=size[0], height=2 * size[1])

    return None


def mesh_geom_arrays(model: mujoco.MjModel, geom_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and faces of a mesh geom, straight from the model's packed mesh arrays.

    All meshes share one big ``mesh_vert`` array; each mesh owns a slice of it starting at
    ``mesh_vertadr``. Face indices are relative to that start.

    Args:
        model: The MuJoCo model.
        geom_id: Index of a geom of type mjGEOM_MESH.

    Returns:
        ``(vertices, faces)``: shape (V, 3) metres in the geom frame, and shape (F, 3) indices.
    """
    mesh_id = model.geom_dataid[geom_id]

    first_vertex = model.mesh_vertadr[mesh_id]
    n_vertices = model.mesh_vertnum[mesh_id]
    vertices = model.mesh_vert[first_vertex:first_vertex + n_vertices]

    first_face = model.mesh_faceadr[mesh_id]
    n_faces = model.mesh_facenum[mesh_id]
    faces = model.mesh_face[first_face:first_face + n_faces]

    return vertices.astype(np.float32), faces.astype(np.int32)


def visual_geom_meshes(model: mujoco.MjModel) -> list[GeomMesh]:
    """Every geom worth drawing, as a triangle mesh in its own frame.

    Args:
        model: The MuJoCo model.

    Returns:
        One GeomMesh per visible geom (groups VISIBLE_GROUPS, skipping planes and other types
        ``primitive_mesh`` doesn't handle), in geom-index order.
    """
    meshes = []

    for geom_id in range(model.ngeom):
        if model.geom_group[geom_id] not in VISIBLE_GROUPS:
            continue

        geom_type = model.geom_type[geom_id]

        if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            vertices, faces = mesh_geom_arrays(model, geom_id)
        else:
            primitive = primitive_mesh(geom_type, model.geom_size[geom_id])

            if primitive is None:
                continue  # e.g. the floor plane: the GUI draws its own grid

            vertices = np.asarray(primitive.vertices, dtype=np.float32)
            faces = np.asarray(primitive.faces, dtype=np.int32)

        meshes.append(GeomMesh(geom_id, vertices, faces, geom_color(model, geom_id)))

    return meshes


def geom_poses(data: mujoco.MjData, geom_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Where the given geoms are right now (after the last physics step).

    Args:
        data: The MuJoCo simulation state.
        geom_ids: Geom indices, length N.

    Returns:
        ``(positions, wxyzs)``: shape (N, 3) metres and shape (N, 4) quaternions (w, x, y, z),
        world frame.
    """
    positions = data.geom_xpos[geom_ids].copy()
    wxyzs = np.zeros((len(geom_ids), 4))

    for row, geom_id in enumerate(geom_ids):
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        wxyzs[row] = matrix_to_wxyz(rotation)

    return positions, wxyzs
