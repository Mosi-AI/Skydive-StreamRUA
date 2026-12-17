"""Local CPU-only adaptations applied at install time to pinned dependencies."""

from __future__ import annotations

import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import trimesh
from fast_simplification import simplify


def adapt_imports(root: Path):
    """Avoid importing training, point-cloud and clutter dependencies at startup."""
    envs = root / "envs"

    def replace(relative, before, after):
        path = envs / relative
        text = path.read_text()
        if before in text:
            path.write_text(text.replace(before, after, 1))

    replace("utils/__init__.py", "from .rand_create_cluttered_actor import *\n", "")
    if "\nimport open3d as o3d\n" in (envs / "utils/save_file.py").read_text():
        replace("utils/save_file.py", "import open3d as o3d\n", "")
        replace(
            "utils/save_file.py",
            "    point_cloud = o3d.geometry.PointCloud()",
            "    import open3d as o3d\n    point_cloud = o3d.geometry.PointCloud()",
        )
    replace("camera/camera.py", "import open3d as o3d\n", "")
    replace("camera/camera.py", '    print("missing pytorch3d")', "")
    # robot.py unconditionally imports this symbol even when cuRobo is absent.
    planner = envs / "robot/planner.py"
    source = planner.read_text()
    if "    CuroboPlanner = None" not in source:
        start = source.index("except Exception as e:\n    print('[planner.py]")
        end = source.index("# ********************** MplibPlanner")
        planner.write_text(
            source[:start] + "except ModuleNotFoundError as e:\n"
            "    if e.name != 'curobo':\n        raise\n    CuroboPlanner = None\n\n"
            + source[end:]
        )


def prepare_visuals(folder: Path):
    """Reduce only arm visuals for software rasterization. Keep all collisions."""
    original = ET.parse(folder / "panda.urdf")
    derived = ET.parse(folder / "panda.urdf")
    for link in derived.findall("link"):
        name = link.get("name")
        if name in ("camera", "camera_base"):
            for visual in link.findall("visual"):
                link.remove(visual)
        if name not in {f"panda_link{i}" for i in range(8)}:
            continue
        node = link.find("visual/geometry/mesh")
        path = folder / node.get("filename")
        dest = path.with_name(path.stem + "_cpu.glb")
        scene = trimesh.load(path, force="scene")
        for key, mesh in list(scene.geometry.items()):
            if len(mesh.faces) < 550:
                continue
            mesh.merge_vertices(merge_tex=True, merge_norm=True)
            vertices, faces = simplify(
                mesh.vertices, mesh.faces, target_count=500, agg=7
            )
            reduced = trimesh.Trimesh(vertices=vertices, faces=faces)
            reduced.visual = trimesh.visual.TextureVisuals(
                material=mesh.visual.material
            )
            scene.geometry[key] = reduced
        content = scene.export(file_type="glb", include_normals=True)
        if not dest.exists():
            dest.write_bytes(content)
        node.set("filename", str(dest.relative_to(folder)))

    for tag in ("collision", "inertial", "joint"):
        if [ET.tostring(x) for x in original.iter(tag)] != [
            ET.tostring(x) for x in derived.iter(tag)
        ]:
            raise RuntimeError(f"Visual preparation changed {tag} data")
    target = folder / "panda_stream.urdf"
    if not target.exists():
        derived.write(target, encoding="UTF-8")
    if not target.with_suffix(".srdf").exists():
        shutil.copyfile(folder / "panda.srdf", target.with_suffix(".srdf"))


if __name__ == "__main__":
    source = Path(sys.argv[1])
    adapt_imports(source)
    prepare_visuals(source / "assets/embodiments/franka-panda")
