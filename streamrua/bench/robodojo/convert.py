"""Build local MuJoCo meshes from RoboDojo's USDZ objects and X5 CAD.

This is an offline setup step. The simulation process needs neither OpenUSD
nor a working Isaac installation. Convex collision hulls use full geometry
before the separate visual meshes are decimated.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from zipfile import ZipFile

import fast_simplification
import numpy as np
import trimesh
from PIL import Image
from pxr import Usd, UsdGeom
from scipy.spatial import cKDTree

from .assets import ASSETS, HOME, LAYOUT, MANIFEST, digest, ensure_assets


def simplify(vertices, faces, limit):
    if len(faces) <= limit:
        return vertices, faces
    return fast_simplification.simplify(
        np.ascontiguousarray(vertices, dtype=np.float64),
        np.ascontiguousarray(faces, dtype=np.int32),
        target_count=limit,
    )


def obj(path, vertices, faces, uv=None):
    """Write UVs per corner so material seams need no duplicate geometry."""
    indices = np.asarray(faces, dtype=np.int32)
    with path.open("w") as stream:
        np.savetxt(stream, vertices, fmt="v %.8g %.8g %.8g")
        if uv is None:
            np.savetxt(stream, indices + 1, fmt="f %d %d %d")
        else:
            np.savetxt(stream, uv.reshape(-1, 2), fmt="vt %.8g %.8g")
            pairs = np.stack(
                [indices + 1, 1 + np.arange(indices.size).reshape(-1, 3)], axis=-1
            )
            np.savetxt(stream, pairs.reshape(-1, 6), fmt="f %d/%d %d/%d %d/%d")


def visual(path, points, faces, uv, limit):
    # Fuse duplicated corners before quadric decimation. Transfer an intact
    # source triangle's UVs to each reduced face. Sampling the three corners
    # independently would interpolate across unrelated texture atlas islands.
    ids, corners = np.unique(faces.ravel(), return_inverse=True)
    vertices = points[ids]
    indices = corners.reshape(-1, 3)
    if len(indices) > limit:
        vertices, inv = np.unique(vertices, axis=0, return_inverse=True)
        indices = inv[indices]
        vertices, indices = simplify(vertices, indices, limit)
        if uv is not None:
            tree = cKDTree(points[faces].mean(axis=1))
            uv = uv[tree.query(vertices[indices].mean(axis=1))[1]]
    obj(path, vertices, indices, uv)


def material(prim, archive, out):
    """Keep the authored base color texture or linear base color factor."""
    material_path = prim.GetRelationship("material:binding").GetTargets()[0]
    mat = prim.GetStage().GetPrimAtPath(material_path)
    for shader in mat.GetChildren():
        if shader.GetName() in {"tex_base_color", "baseColorTex"}:
            name = (
                "inputs:file"
                if shader.GetName() == "tex_base_color"
                else "inputs:texture"
            )
            entry = shader.GetAttribute(name).Get().path.removeprefix("./")
            with Image.open(io.BytesIO(archive.read(entry))) as image:
                image.thumbnail((768, 768))
                image.convert("RGB").save(out.with_suffix(".png"))
            return None
    rgb = next(
        s.GetAttribute("inputs:base_color_factor").Get()
        for s in mat.GetChildren()
        if s.GetAttribute("inputs:base_color_factor").HasValue()
    )
    return (np.array(rgb) ** (1 / 2.2)).tolist()


def convert_object(tag, record, directory):
    family = "Clutter" if record.get("type") == "cluttered" else "Rigid"
    folder = ASSETS / "Object/RoboDojo" / family / tag / f"{record['category_idx']:05}"
    path = folder / "object.usdz"
    stage = Usd.Stage.Open(str(path))
    (mesh,) = [
        UsdGeom.Mesh(p)
        for p in stage.Traverse()
        if p.IsA(UsdGeom.Mesh) and "/visual" in str(p.GetPath())
    ]
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    transform = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    points = (points @ transform[:3, :3] + transform[3, :3]) * record["scale"]
    bbox = json.loads((folder / "metadata.json").read_text())["geometry"][
        "aligned_bbox"
    ]
    if not np.allclose(np.ptp(points, axis=0), bbox["extents"], atol=0.0003):
        raise ValueError(f"{tag} geometry does not match RoboDojo metadata")
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError(f"Expected triangles in {path}")
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    # The released layout has a single mesh per visible object. Use a full
    # convex envelope as the MuJoCo contact shape even for textured subsets.
    hull = trimesh.convex.convex_hull(points)
    obj(directory / f"{tag}_hull.obj", hull.vertices, hull.faces)
    api = UsdGeom.PrimvarsAPI(mesh)
    coords = api.GetPrimvar("st") or api.GetPrimvar("uv")
    data = np.asarray(coords.ComputeFlattened())
    uv = (
        data[faces] if coords.GetInterpolation() == "vertex" else data.reshape(-1, 3, 2)
    )
    subsets = [c for c in mesh.GetPrim().GetChildren() if c.IsA(UsdGeom.Subset)]
    parts = []
    with ZipFile(path) as archive:
        for i, prim in enumerate(subsets or [mesh.GetPrim()]):
            out = directory / f"{tag}_{i}"
            rgb = material(prim, archive, out)
            take = prim.GetAttribute("indices").Get() if subsets else slice(None)
            budget = 10000 if tag == "car" else 1250
            visual(
                out.with_suffix(".obj"),
                points,
                faces[take],
                uv[take] if rgb is None else None,
                budget,
            )
            parts.append({"name": out.name, "color": rgb})
    return parts


def build(output: Path):
    scene = json.loads((ASSETS / LAYOUT).read_text())
    for tag, (record,) in scene["Rigid"].items():
        print(f"Converting {tag}", flush=True)
        record["parts"] = convert_object(tag, record, output)
    for path in sorted((ASSETS / "Robots/x5/meshes").iterdir()):
        if path.suffix not in {".STL", ".glb"}:
            continue
        robot = trimesh.load(path, force="mesh")
        vertices, faces = simplify(robot.vertices, robot.faces, 950)
        obj(output / (path.stem + ".obj"), vertices, faces)
    with Image.open(
        ASSETS / "Material/material_0122/Mahogany_Planks_BaseColor.png"
    ) as image:
        image.thumbnail((1024, 1024))
        image.convert("RGB").save(output / "table.png")
    (output / "layout.json").write_text(json.dumps(scene, indent=2))


def main():
    import tempfile

    ensure_assets()
    key = digest(Path(__file__))[:12] + "-" + digest(MANIFEST)[:12]
    target = HOME / ("meshes-" + key)
    if not target.exists():
        temp = Path(tempfile.mkdtemp(dir=HOME, prefix="conversion-"))
        print(f"Working directory {temp}", flush=True)
        build(temp)
        temp.rename(target)
    print(f"Converted assets ready in {target}")


if __name__ == "__main__":
    main()
