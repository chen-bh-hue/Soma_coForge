"""Regenerate the MuJoCo robot from Arm_model_URDF's xacro sources.

Run from any directory with the repository's Python environment:
    python -m mujoco_simu.model.jetarm_6dof.rebuild_from_urdf

Requires xacro, MuJoCo and SciPy. The generated URDF/MJCF are packaged so
consumers of mujoco_simu do not need xacro or the source ROS workspace.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import xacro


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SOURCE = REPO / "Arm_model_URDF" / "jetarm_6dof_description" / "urdf"
INCLUDES = (
    "jetarm_6dof_description.urdf.xacro",
    "arm.urdf.xacro",
    "connect.urdf.xacro",
    "gripper.urdf.xacro",
    "depth_camera.urdf.xacro",
    "materials.xacro",
)


def _origin(element: ET.Element | None) -> tuple[str, str]:
    if element is None:
        return "0 0 0", "1 0 0 0"
    position = element.get("xyz", "0 0 0")
    rpy = np.fromstring(element.get("rpy", "0 0 0"), sep=" ")
    xyzw = Rotation.from_euler("xyz", rpy).as_quat()
    quat = np.r_[xyzw[3], xyzw[:3]]
    return position, " ".join(f"{x:.16g}" for x in quat)


def _make_urdf() -> ET.Element:
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        for filename in INCLUDES:
            source = (SOURCE / filename).read_text(encoding="utf-8")
            # xacro's ROS package lookup is unavailable outside a ROS install.
            source = source.replace("$(find jetarm_6dof_description)", temp.as_posix())
            (temp / filename).write_text(source, encoding="utf-8")
        lines = ['<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="jetarm_6dof">']
        lines.extend(f'<xacro:include filename="{(temp / name).as_posix()}"/>'
                     for name in INCLUDES)
        lines.extend((
            '<link name="world"/>',
            '<xacro:jetarm_6dof parent="world" prefix="" camera_type="GEMINI">'
            '<origin xyz="0 0 0" rpy="0 0 0"/></xacro:jetarm_6dof>',
            '</robot>',
        ))
        assembly = temp / "assembly.xacro"
        assembly.write_text("\n".join(lines), encoding="utf-8")
        root = ET.fromstring(xacro.process_file(str(assembly)).toxml())

    for mesh in root.iter("mesh"):
        filename = mesh.get("filename")
        if filename is not None:
            if "/meshes/" not in filename:
                raise ValueError(f"Unexpected URDF mesh path: {filename}")
            mesh.set("filename", "../meshes/" + filename.split("/meshes/", 1)[1])
    extension = ET.SubElement(root, "mujoco")
    ET.SubElement(extension, "compiler", fusestatic="false")
    return root


def _add_visuals(model: ET.Element, urdf: ET.Element) -> None:
    assets = model.find("asset")
    assert assets is not None
    bodies = {body.get("name"): body for body in model.iter("body")}
    materials = {}
    for material in urdf.findall("material"):
        color = material.find("color")
        if color is not None:
            materials[material.get("name")] = color.get("rgba")

    for link in urdf.findall("link"):
        body = bodies.get(link.get("name"))
        if body is None:
            continue
        for number, visual in enumerate(link.findall("visual")):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            asset_name = f"visual_{link.get('name')}_{number}"
            ET.SubElement(assets, "mesh", name=asset_name,
                          file=mesh.get("filename"),
                          scale=mesh.get("scale", "1 1 1"))
            pos, quat = _origin(visual.find("origin"))
            color = visual.find("material/color")
            material = visual.find("material")
            rgba = (color.get("rgba") if color is not None else
                    materials.get(material.get("name")) if material is not None else None)
            attrs = dict(name=f"visual_{link.get('name')}_{number}", type="mesh",
                         mesh=asset_name, pos=pos, quat=quat, group="1",
                         density="0", contype="0", conaffinity="0")
            if rgba:
                attrs["rgba"] = rgba
            ET.SubElement(body, "geom", attrs)

    # MuJoCo's URDF converter imports collision meshes but omits visuals when
    # both are present. Keep collision geoms separate from the URDF visuals.
    for body in bodies.values():
        for geom in body.findall("geom"):
            if not geom.get("name", "").startswith("visual_"):
                geom.set("group", "3")
                if body.get("name") in ("l_out_link", "r_out_link"):
                    # The broadphase body masks are compiled from these values.
                    # Changing geom masks after compilation cannot enable a
                    # body that was initially marked non-collidable.
                    geom.set("contype", "2")
                    geom.set("conaffinity", "1")
                else:
                    geom.set("contype", "0")
                    geom.set("conaffinity", "0")


def _add_chassis(model: ET.Element) -> None:
    world = model.find("worldbody")
    assert world is not None
    arm = world.find("body[@name='base_link']")
    if arm is None:
        raise ValueError("URDF import did not contain base_link")
    world.remove(arm)

    chassis = ET.SubElement(world, "body", name="chassis")
    for name, axis, kind in (("x", "1 0 0", "slide"),
                             ("y", "0 1 0", "slide"),
                             ("yaw", "0 0 1", "hinge")):
        ET.SubElement(chassis, "joint", name=name, type=kind, axis=axis)
    ET.SubElement(chassis, "geom", name="chassis_plate", type="box",
                  pos="0 0 -0.004", size="0.12 0.15 0.004",
                  rgba="0.22 0.24 0.28 1", group="1", density="0",
                  contype="0", conaffinity="0")
    for suffix, x, y in (("lf", -.06, .1325), ("rf", .06, .1325),
                         ("lb", -.06, -.1325), ("rb", .06, -.1325)):
        ET.SubElement(chassis, "site", name=f"base_hole_{suffix}",
                      pos=f"{x} {y} 0", size="0.002", rgba="1 1 1 0")
    for suffix, x, y in (("lf", -.1075, .1105), ("rf", .1075, .1105),
                         ("lb", -.1075, -.0875), ("rb", .1075, -.0875)):
        ET.SubElement(chassis, "geom", name=f"wheel_{suffix}", type="cylinder",
                      pos=f"{x} {y} -0.037", quat="0.7071067811865476 0 0.7071067811865476 0",
                      size="0.048 0.0225", density="0", group="1",
                      contype="0", conaffinity="0", rgba="0.1 0.1 0.1 1")

    # The URDF rotates all base meshes -90 degrees in base_link. Rotate the
    # complete URDF assembly +90 degrees on the chassis to align its holes.
    mount = ET.SubElement(chassis, "body", name="arm_mount",
                          pos="0 0.085 -0.005",
                          quat="0.7071067811865476 0 0 0.7071067811865476")
    mount.append(arm)
    for suffix, x, y in (("lf", -.06, .0475), ("rf", .06, .0475),
                         ("lb", -.06, -.2175), ("rb", .06, -.2175)):
        # Coordinates in model.py describe the native base STL. URDF visual
        # rotation places the corresponding point at (y, -x) in base_link.
        ET.SubElement(arm, "site", name=f"arm_hole_{suffix}",
                      pos=f"{y} {-x} 0.005", size="0.002", rgba="1 1 1 0")


def _add_fingertip_sites(model: ET.Element) -> None:
    bodies = {body.get("name"): body for body in model.iter("body")}
    ET.SubElement(bodies["l_out_link"], "site", name="left_fingertip",
                  pos="0.006 -0.006 0.03", size="0.002", rgba="1 1 1 0")
    ET.SubElement(bodies["r_out_link"], "site", name="right_fingertip",
                  pos="0.006 0.006 0.03", size="0.002", rgba="1 1 1 0")


def rebuild() -> None:
    urdf = _make_urdf()
    urdf_path = HERE / "original_arm.urdf"
    ET.indent(urdf)
    ET.ElementTree(urdf).write(urdf_path, encoding="utf-8", xml_declaration=True)
    imported = mujoco.MjModel.from_xml_path(str(urdf_path))
    with tempfile.TemporaryDirectory() as temporary:
        converted = Path(temporary) / "converted.xml"
        mujoco.mj_saveLastXML(str(converted), imported)
        model = ET.parse(converted).getroot()
    compiler = model.find("compiler")
    assert compiler is not None
    compiler.set("fusestatic", "false")
    _add_visuals(model, urdf)
    _add_chassis(model)
    _add_fingertip_sites(model)
    for mimic in model.findall("equality/joint"):
        mimic.set("solref", "0.005 1")
    for joint in model.iter("joint"):
        if joint.get("name") in ("r_joint", "l_joint", "l_in_joint", "l_out_joint",
                                 "r_in_joint", "r_out_joint"):
            joint.set("armature", "1e-6")
            joint.set("damping", "0.01")
            # Real servo travel -5..90 deg maps to URDF linkage 95..0 deg.
            # Widen the imported 90 deg CAD limit without changing geometry.
            joint.set("range", "-1.6580627893946132 1.6580627893946132")
    ET.indent(model)
    target = HERE / "jetarm_6dof.xml"
    ET.ElementTree(model).write(target, encoding="utf-8")
    mujoco.MjModel.from_xml_path(str(target))


if __name__ == "__main__":
    rebuild()
