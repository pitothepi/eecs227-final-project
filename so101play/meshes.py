"""The arm's 3D shape for the browser, read straight from the MJCF file and its STL meshes.

The robot model file (MJCF) already says everything needed to draw the robot. Each *body* is a
link, placed relative to its parent (``pos``/``quat``) and turned by its joint. Each *geom* is a
shape fixed on a body: a triangle mesh (an STL file) or a primitive (box, sphere, ...). So the
playground sends each geom's triangles to the browser once, then every frame only moves them:
``geom_poses(q)`` walks the body tree for the joint angles ``q`` and says where every geom is.

This is plain numpy + trimesh on purpose: MuJoCo has no Windows-on-ARM build, and the
playground must draw the *real* arm there. In WSL the tests check the result against MuJoCo's
own placement of every geom (tests/test_playground_meshes.py).

The SO-101 model has two copies of every part: a visual one (group 2) and a collision one
(group 3, the copy physics uses). We draw the groups MuJoCo's own viewer shows by default.

Read next: ``session.py``.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import trimesh  # comes with viser; loads the STL files and builds primitive shapes

from so101ik import ROBOT_XML
from so101ik.kinematics import JOINT_NAMES, axis_angle_matrix, quat_to_matrix
from so101play.poses import matrix_to_wxyz

#: Geom groups to draw. MuJoCo's viewer shows 0-2 by default; the SO-101 puts its collision
#: copies in group 3, so drawing those too would double every part.
VISIBLE_GROUPS = (0, 1, 2)

#: Sphere smoothness (icosphere subdivisions). Higher = rounder, more triangles to send.
SPHERE_SUBDIVISIONS = 2

#: Angle the gripper (jaw) joint is drawn at, radians. The sim holds it at 0, and the real
#: gripper is held fixed too, so the picture shows it there.
GRIPPER_DRAW_ANGLE = 0.0

#: MuJoCo's colour for a geom with neither a material nor its own rgba.
DEFAULT_RGBA = (0.5, 0.5, 0.5, 1.0)


@dataclass
class GeomMesh:
    """One drawable geom.

    Attributes:
        geom_id: Index of this geom in the list ``visual_geom_meshes`` returns (and in the rows
            ``geom_poses`` returns for it).
        name: The geom's ``name`` in the MJCF, or "" if it has none.
        vertices: Vertex positions in the geom's own frame, shape (V, 3), metres, float32.
        faces: Triangles as vertex indices, shape (F, 3), int32.
        color: RGB colour, shape (3,), uint8.
    """

    geom_id: int
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    color: np.ndarray


@dataclass
class _Body:
    """One body (link) of the tree: where it sits on its parent, and the joints that turn it.

    Attributes:
        parent: Index of the parent body in the body list (-1 for the world).
        pos: Offset from the parent, shape (3,), metres.
        rot: Rotation relative to the parent, shape (3, 3).
        joints: (joint name, axis shape (3,)) for each hinge joint on this body, in XML order.
    """

    parent: int
    pos: np.ndarray
    rot: np.ndarray
    joints: list[tuple[str, np.ndarray]]


@dataclass
class _Geom:
    """A visual geom: the body it is fixed to, where on that body, and its mesh."""

    body: int
    pos: np.ndarray
    rot: np.ndarray
    mesh: GeomMesh


@dataclass
class _ArmModel:
    """Everything parsed from the MJCF: bodies in tree order (parents first) and visual geoms."""

    bodies: list[_Body]
    geoms: list[_Geom]


def _vec(attributes: dict, key: str, default: str) -> np.ndarray:
    """A space-separated number attribute as a float array."""
    return np.array([float(v) for v in attributes.get(key, default).split()])


def _offset(attributes: dict, what: str) -> tuple[np.ndarray, np.ndarray]:
    """Position (3,) and rotation (3, 3) from pos/quat attributes (the only forms supported)."""
    for unsupported in ("euler", "axisangle", "xyaxes", "zaxis", "fromto"):
        if unsupported in attributes:
            raise ValueError(f"{what}: only pos/quat placements are supported, not {unsupported!r}")

    return _vec(attributes, "pos", "0 0 0"), quat_to_matrix(_vec(attributes, "quat", "1 0 0 0"))


def _class_defaults(root: ET.Element) -> dict[str, dict]:
    """Default geom attributes per class, each class inheriting from the class it is nested in.

    Unnamed ``<default>`` blocks are MuJoCo's top class, "main".

    Returns:
        {class name: {attribute: value}}.
    """
    defaults = {"main": {}}

    def visit(element: ET.Element, inherited: dict) -> None:
        name = element.get("class", "main")
        geom = element.find("geom")
        attributes = {**inherited, **(geom.attrib if geom is not None else {})}
        defaults[name] = {**defaults.get(name, {}), **attributes}

        for child in element.findall("default"):
            visit(child, defaults[name])

    for top in root.findall("default"):
        visit(top, {})

    return defaults


def _mesh_assets(root: ET.Element, xml_path: Path) -> tuple[dict, dict]:
    """The mesh files and material colours declared in ``<asset>``.

    Returns:
        ``(meshes, materials)``: {mesh name: (STL path, scale shape (3,))} and
        {material name: rgba shape (4,)}. A mesh's name defaults to its file name's stem.
    """
    compiler = root.find("compiler")
    meshdir = compiler.get("meshdir", "") if compiler is not None else ""
    folder = xml_path.parent / meshdir
    meshes, materials = {}, {}

    for asset in root.findall("asset"):
        for mesh in asset.findall("mesh"):
            file = mesh.get("file")
            name = mesh.get("name", Path(file).stem)
            meshes[name] = (folder / file, _vec(mesh.attrib, "scale", "1 1 1"))

        for material in asset.findall("material"):
            materials[material.get("name")] = _vec(material.attrib, "rgba", "1 1 1 1")

    return meshes, materials


def primitive_mesh(geom_type: str, size: np.ndarray) -> trimesh.Trimesh | None:
    """A triangle mesh for a primitive geom, sized like MuJoCo's (sizes are half-extents).

    Args:
        geom_type: The MJCF geom type: "box", "sphere", "ellipsoid", "capsule" or "cylinder".
        size: The geom's ``size`` attribute, metres (meaning depends on the type, as in MuJoCo).

    Returns:
        The mesh, centred on the geom frame, or None for types it doesn't draw (e.g. "plane").
    """
    if geom_type == "box":
        return trimesh.creation.box(extents=2 * size[:3])

    if geom_type == "sphere":
        return trimesh.creation.icosphere(subdivisions=SPHERE_SUBDIVISIONS, radius=size[0])

    if geom_type == "ellipsoid":
        sphere = trimesh.creation.icosphere(subdivisions=SPHERE_SUBDIVISIONS, radius=1.0)
        sphere.apply_scale(size[:3])
        return sphere

    if geom_type == "capsule":
        return trimesh.creation.capsule(height=2 * size[1], radius=size[0])

    if geom_type == "cylinder":
        return trimesh.creation.cylinder(radius=size[0], height=2 * size[1])

    return None


def _geom_mesh(attributes: dict, geom_id: int, meshes: dict, materials: dict) -> GeomMesh | None:
    """The drawable mesh of one geom (attributes already merged with its class defaults).

    Returns:
        The GeomMesh, or None for a geom it doesn't draw (e.g. the floor plane).
    """
    geom_type = attributes.get("type", "sphere")  # MuJoCo's default geom type

    if geom_type == "mesh":
        path, scale = meshes[attributes["mesh"]]
        shape = trimesh.load(path, force="mesh")
        vertices = np.asarray(shape.vertices) * scale
    else:
        shape = primitive_mesh(geom_type, _vec(attributes, "size", "0 0 0"))

        if shape is None:
            return None

        vertices = np.asarray(shape.vertices)

    # MuJoCo uses the material's colour when there is one, else the geom's own rgba.
    if "material" in attributes:
        rgba = materials[attributes["material"]]
    else:
        rgba = _vec(attributes, "rgba", " ".join(str(c) for c in DEFAULT_RGBA))

    return GeomMesh(
        geom_id=geom_id,
        name=attributes.get("name", ""),
        vertices=vertices.astype(np.float32),
        faces=np.asarray(shape.faces).astype(np.int32),
        color=np.round(255 * rgba[:3]).astype(np.uint8),
    )


def _body_joints(element: ET.Element) -> list[tuple[str, np.ndarray]]:
    """The hinge joints on a body, as (name, axis).

    Raises:
        ValueError: For a non-hinge joint, or a joint not at the body origin (as in Kinematics).
    """
    joints = []

    for joint in element.findall("joint"):
        name = joint.get("name", "")

        if joint.get("type", "hinge") != "hinge":
            raise ValueError(f"joint {name!r}: only hinge joints are supported")

        if np.any(_vec(joint.attrib, "pos", "0 0 0") != 0.0):
            raise ValueError(f"joint {name!r}: only joints at the body origin are supported")

        joints.append((name, _vec(joint.attrib, "axis", "0 0 1")))

    return joints


class _Parser:
    """Walks the MJCF body tree once, collecting bodies and visible geoms (used by load_arm_model)."""


    def __init__(self, root: ET.Element, xml_path: Path):
        self.defaults = _class_defaults(root)
        self.meshes, self.materials = _mesh_assets(root, xml_path)
        self.bodies: list[_Body] = []
        self.geoms: list[_Geom] = []


    def visit(self, element: ET.Element, parent: int, childclass: str) -> None:
        """Add this body (the world when parent is -1), its visible geoms, then its children."""
        if parent < 0:
            pos, rot, joints = np.zeros(3), np.eye(3), []
        else:
            pos, rot = _offset(element.attrib, f"body {element.get('name')!r}")
            joints = _body_joints(element)

        index = len(self.bodies)
        self.bodies.append(_Body(parent, pos, rot, joints))
        childclass = element.get("childclass", childclass)

        for geom in element.findall("geom"):
            self.add_geom(geom, index, childclass)

        for child in element.findall("body"):
            self.visit(child, index, childclass)


    def add_geom(self, geom: ET.Element, body: int, childclass: str) -> None:
        """Add one geom if it is in a visible group and of a type we draw."""
        attributes = {**self.defaults.get(geom.get("class", childclass), {}), **geom.attrib}

        if int(attributes.get("group", "0")) not in VISIBLE_GROUPS:
            return

        mesh = _geom_mesh(attributes, len(self.geoms), self.meshes, self.materials)

        if mesh is None:
            return

        pos, rot = _offset(attributes, f"geom {attributes.get('name', '')!r}")
        self.geoms.append(_Geom(body, pos, rot, mesh))


@cache
def load_arm_model(xml_path: Path = ROBOT_XML) -> _ArmModel:
    """Parse an MJCF file into bodies and visible geoms (cached: the STL files load once).

    Args:
        xml_path: The robot MJCF (default: the vendored SO-101).

    Returns:
        The parsed model.

    Raises:
        ValueError: If the file uses placements or joints this parser doesn't support.
    """
    root = ET.parse(xml_path).getroot()
    parser = _Parser(root, Path(xml_path))
    parser.visit(root.find("worldbody"), parent=-1, childclass="main")

    return _ArmModel(parser.bodies, parser.geoms)


def visual_geom_meshes(xml_path: Path = ROBOT_XML) -> list[GeomMesh]:
    """Every geom worth drawing, as a triangle mesh in its own frame.

    Args:
        xml_path: The robot MJCF (default: the vendored SO-101).

    Returns:
        One GeomMesh per visible geom (groups VISIBLE_GROUPS, skipping planes), in XML order.
    """
    return [geom.mesh for geom in load_arm_model(Path(xml_path)).geoms]


def _joint_angle(name: str, q: np.ndarray, gripper: float) -> float:
    """The angle to draw a joint at: q for the arm joints, ``gripper`` for the jaw, else 0."""
    if name in JOINT_NAMES:
        return float(q[JOINT_NAMES.index(name)])

    if name == "gripper":
        return gripper

    return 0.0


def body_poses(model: _ArmModel, q: np.ndarray, gripper: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """World pose of every body for these joint angles (parents come before children).

    Args:
        model: From ``load_arm_model``.
        q: Arm joint angles, shape (5,), radians, kinematics.JOINT_NAMES order.
        gripper: Gripper joint angle, radians.

    Returns:
        One (position shape (3,) metres, rotation shape (3, 3)) per body, world frame.
    """
    poses = []

    for body in model.bodies:
        if body.parent < 0:
            poses.append((body.pos, body.rot))
            continue

        # Offset from the parent, then turn about each joint axis (as in Kinematics._forward).
        parent_pos, parent_rot = poses[body.parent]
        pos = parent_pos + parent_rot @ body.pos
        rot = parent_rot @ body.rot

        for name, axis in body.joints:
            rot = rot @ axis_angle_matrix(axis, _joint_angle(name, q, gripper))

        poses.append((pos, rot))

    return poses


def geom_poses(
    q: np.ndarray,
    geom_ids: list[int],
    xml_path: Path = ROBOT_XML,
    gripper: float = GRIPPER_DRAW_ANGLE,
) -> tuple[np.ndarray, np.ndarray]:
    """Where the given geoms are for these joint angles.

    Args:
        q: Arm joint angles, shape (5,), radians.
        geom_ids: Indices into ``visual_geom_meshes(xml_path)``, length N.
        xml_path: The robot MJCF (default: the vendored SO-101).
        gripper: Gripper joint angle, radians.

    Returns:
        ``(positions, wxyzs)``: shape (N, 3) metres and shape (N, 4) quaternions (w, x, y, z),
        world frame.
    """
    model = load_arm_model(Path(xml_path))
    bodies = body_poses(model, q, gripper)
    positions = np.zeros((len(geom_ids), 3))
    wxyzs = np.zeros((len(geom_ids), 4))

    for row, geom_id in enumerate(geom_ids):
        geom = model.geoms[geom_id]
        body_pos, body_rot = bodies[geom.body]
        positions[row] = body_pos + body_rot @ geom.pos
        wxyzs[row] = matrix_to_wxyz(body_rot @ geom.rot)

    return positions, wxyzs
