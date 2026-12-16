"""Generate a MuJoCo scene from the pinned General Pickup layout and X5 URDF."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .assets import ASSETS, HOME, MANIFEST, digest
from .kinematics import BASES, TCP


def numbers(values):
    return " ".join(map(str, values))


def make_arm(world, actuator, side, robot):
    links = {link.get("name"): link for link in robot.findall("link")}
    base = ET.SubElement(
        world, "body", name=side + "_base", pos=numbers(BASES[side]), quat="1 0 0 1"
    )
    ET.SubElement(
        base,
        "geom",
        type="mesh",
        mesh="base_link",
        material="graphite",
        contype="0",
        conaffinity="0",
    )
    bodies = {"base_link": base}
    for joint in robot.findall("joint"):
        origin = joint.find("origin")
        link = joint.find("child").get("link")
        parent = bodies[joint.find("parent").get("link")]
        fixed = joint.get("type") == "fixed"
        name = side + "_" + link
        body = ET.SubElement(
            parent,
            "body",
            name=name,
            pos=origin.get("xyz"),
            euler=origin.get("rpy"),
            gravcomp="1",
        )
        bodies[link] = body
        visual = links[link].find("visual")
        metal = "ivory" if link == "link3" else "graphite"
        finger = link in {"link7", "link8"}
        geom = ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh=link,
            material=metal,
            euler=visual.find("origin").get("rpy"),
            density="0",
            contype="2",
            conaffinity="1",
        )
        if fixed or finger:
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
        if fixed:
            continue
        inertial = links[link].find("inertial")
        inertia = inertial.find("inertia")
        ET.SubElement(
            body,
            "inertial",
            mass=inertial.find("mass").get("value"),
            pos=inertial.find("origin").get("xyz"),
            fullinertia=numbers(
                inertia.get("i" + key) for key in ("xx", "yy", "zz", "xy", "xz", "yz")
            ),
        )
        limits = joint.find("limit")
        travel = limits.get("lower") + " " + limits.get("upper")
        joint_name = side + "_" + joint.get("name")
        ET.SubElement(
            body,
            "joint",
            name=joint_name,
            type="slide" if finger else "hinge",
            axis=joint.find("axis").get("xyz"),
            range=travel,
            armature="0.01",
        )
        ET.SubElement(
            actuator,
            "position",
            name=joint_name,
            joint=joint_name,
            kp="2300" if finger else "4400",
            kv="100" if finger else "40",
            ctrlrange=travel,
            forcerange="-100 100",
        )
        if link == "link6":
            ET.SubElement(
                body,
                "site",
                name=side + "_tcp",
                pos=f"{TCP} 0 0",
                size=".002",
                rgba="0 0 0 0",
            )
        if finger:
            # Contact pads inscribed in the X5 finger CAD, with a small
            # rounded edge. Only the opposed pads count towards a grasp.
            sign = -1 if link == "link7" else 1
            ET.SubElement(
                body,
                "geom",
                name=name + "_pad",
                type="box",
                pos=f"0.056 {sign * 0.02299} 0",
                size=".014 .0015 .0085",
                rgba="0 0 0 0",
                density="0",
                contype="2",
                conaffinity="1",
                friction="1.4 0.005 0.0003",
                condim="6",
                priority="1",
            )
            ET.SubElement(
                body,
                "geom",
                type="box",
                pos=f".019 {sign * 0.011} 0",
                size=".018 .008 .012",
                rgba="0 0 0 0",
                density="0",
                contype="2",
                conaffinity="1",
            )


def scene_xml():
    key = (
        digest(Path(__file__).with_name("convert.py"))[:12]
        + "-"
        + digest(MANIFEST)[:12]
    )
    directory = HOME / ("meshes-" + key)
    if not (directory / "layout.json").is_file():
        raise FileNotFoundError("Run /bin/bash tools/setup_robodojo.sh from v01 first")
    layout = json.loads((directory / "layout.json").read_text())
    root = ET.Element("mujoco", model="RoboDojo General Pickup 0/3 CPU port")
    ET.SubElement(
        root,
        "compiler",
        angle="radian",
        eulerseq="XYZ",
        assetdir=str(directory),
        autolimits="true",
        balanceinertia="true",
        usethread="false",
    )
    ET.SubElement(
        root,
        "option",
        timestep=".002",
        integrator="implicitfast",
        cone="elliptic",
        impratio="10",
        iterations="60",
        tolerance="1e-10",
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="768", offheight="576")
    ET.SubElement(visual, "quality", offsamples="0", shadowsize="1024")
    ET.SubElement(visual, "map", znear=".01", zfar="8")
    ET.SubElement(
        visual,
        "headlight",
        ambient=".38 .38 .4",
        diffuse=".22 .22 .22",
        specular=".025 .025 .025",
    )
    defaults = ET.SubElement(root, "default")
    ET.SubElement(
        defaults,
        "geom",
        solref=".006 1",
        solimp=".95 .99 .001",
        friction="1 .003 .0001",
        condim="4",
    )
    assets = ET.SubElement(root, "asset")
    for path in sorted(directory.glob("*.obj")):
        ET.SubElement(assets, "mesh", name=path.stem, file=path.name)
    for path in sorted(directory.glob("*.png")):
        ET.SubElement(assets, "texture", name=path.stem, type="2d", file=path.name)
        ET.SubElement(
            assets,
            "material",
            name=path.stem,
            texture=path.stem,
            specular=".09",
            shininess=".25",
            texrepeat="1 1",
        )
    ET.SubElement(
        assets, "material", name="graphite", rgba=".19 .206 .227 1", specular=".38"
    )
    ET.SubElement(
        assets, "material", name="ivory", rgba=".83 .85 .87 1", specular=".28"
    )
    world = ET.SubElement(root, "worldbody")
    actuator = ET.SubElement(root, "actuator")
    ET.SubElement(
        world,
        "light",
        pos="-.5 .45 2.2",
        dir=".35 -.32 -1",
        directional="true",
        diffuse=".41 .395 .38",
        specular=".12 .12 .12",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "light",
        pos=".55 -.65 1.7",
        dir="-.2 .3 -.8",
        directional="true",
        diffuse=".14 .15 .16",
        specular=".07 .07 .08",
        castshadow="false",
    )
    ET.SubElement(
        world,
        "camera",
        name="overview",
        pos=".27 .42 1.52",
        xyaxes="-.54 .105 0 -.072975 -.3753 .302625",
        fovy="38",
    )
    ET.SubElement(
        world,
        "geom",
        type="plane",
        size="3 3 .1",
        rgba=".46 .51 .56 1",
        contype="0",
        conaffinity="0",
    )
    table = layout["Table"]
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="box",
        material="table",
        size=numbers(np.asarray(table["scale"]) / 2),
        pos=numbers(table["default_pos"]),
        quat=numbers(table["default_ori"]),
        contype="0",
        conaffinity="0",
    )
    # Plane vs convex mesh gives multiple support contacts on a flat base.
    surface = table["default_pos"][2] + table["scale"][2] / 2
    ET.SubElement(
        world,
        "geom",
        name="support",
        type="plane",
        pos=f"0 0 {surface}",
        size=".7 .55 .1",
        conaffinity="3",
        rgba="0 0 0 0",
    )
    robot = ET.parse(ASSETS / "Robots/x5/X5A.urdf")
    for side in BASES:
        make_arm(world, actuator, side, robot)
    for tag, (record,) in layout["Rigid"].items():
        body = ET.SubElement(
            world,
            "body",
            name=tag,
            pos=numbers(record["default_pos"]),
            quat=numbers(record["default_ori"]),
        )
        ET.SubElement(body, "freejoint", name=tag)
        ET.SubElement(
            body,
            "geom",
            name=tag,
            type="mesh",
            mesh=tag + "_hull",
            mass=str(record["physics"]["mass"]),
            conaffinity="3",
            rgba="0 0 0 0",
        )
        for part in record["parts"]:
            params = (
                {"material": part["name"]}
                if part["color"] is None
                else {"rgba": numbers(part["color"] + [1])}
            )
            ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh=part["name"],
                density="0",
                contype="0",
                conaffinity="0",
                **params,
            )
    return ET.tostring(root, encoding="unicode"), list(layout["Rigid"])
