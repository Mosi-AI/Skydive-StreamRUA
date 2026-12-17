"""Materials and geometry for the native simulation, including bin collisions."""

from __future__ import annotations

import numpy as np
import sapien
from sapien import render


def _material(color, roughness=0.62, metallic=0):
    return render.RenderMaterial(
        base_color=[*color, 1], roughness=roughness, specular=0.34, metallic=metallic
    )


def _rounded(half, radius, material):
    """A bevel on the *visual* mesh only. Physical walls are full box shapes."""
    half = np.array(half)
    core = half - radius
    points, faces = [], []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for sign in (1, -1):
            side = np.linspace(0.0, radius, 3)
            axis_j = np.r_[-half[j] + side, core[j] + side]
            axis_k = np.r_[-half[k] + side, core[k] + side]
            for a, x in enumerate(axis_j):
                for b, y in enumerate(axis_k):
                    point = np.zeros(3)
                    point[[i, j, k]] = [half[i] * sign, x * sign, y]
                    idx = len(points)
                    points.append(point)
                    if a and b:
                        p = idx - len(axis_k)
                        faces.extend(((p - 1, idx - 1, idx), (p - 1, idx, p)))
    points = np.asarray(points)
    inside = np.clip(points, -core, core)
    normals = points - inside
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return render.RenderShapeTriangleMesh(
        (inside + radius * normals).astype("f"),
        np.asarray(faces, dtype="uint32"),
        normals.astype("f"),
        np.zeros((len(points), 2), dtype="f"),
        material,
    )


def bin_body(scene, side, origin, inner, base, rim, color):
    """Open top, a solid floor and four collidable sides, dimensions in metres."""
    entity = sapien.Entity()
    entity.name = f"{side} bin"
    entity.pose = sapien.Pose(origin)
    physical = sapien.physx.PhysxRigidStaticComponent()
    visual = render.RenderBodyComponent()
    x, y = inner
    t = 0.007
    h = (rim - base) / 2
    floor = _material(0.79 * np.array(color) + 0.145)
    surround = _material(color, 0.37)
    lip = _material(0.91 * np.array(color) + 0.054, 0.37)
    grip = 0.032
    for offset, half, surface in (
        ([0, 0, base / 2], [x + t, y + t, base / 2], floor),
        *(
            ([s * (x + t / 2), 0, base + h - 0.002], [t / 2, y, h - 0.002], surround)
            for s in (1, -1)
        ),
        ([0, -y - t / 2, base + h], [x + t, t / 2, h], surround),
        ([0, y + t / 2, base + h - 0.005], [x + t, t / 2, h - 0.005], surround),
        *(
            (
                [s * (x + t + grip) / 2, y + t / 2, rim - 0.005],
                [(x + t - grip) / 2, t / 2, 0.005],
                lip,
            )
            for s in (1, -1)
        ),
        *(
            ([s * (x + t / 2 + 0.001), 0, rim - 0.002], [t / 2 + 0.001, y, 0.002], lip)
            for s in (1, -1)
        ),
    ):
        local = sapien.Pose(offset)
        collision = sapien.physx.PhysxCollisionShapeBox(
            half_size=half, material=scene.default_physical_material
        )
        collision.local_pose = local
        physical.attach(collision)
        mesh = _rounded(half, 0.0015, surface)
        mesh.local_pose = local
        visual.attach(mesh)
    entity.add_component(physical)
    entity.add_component(visual)
    scene.add_entity(entity)
    return entity


def workbench(scene, table, altitude):
    surface = table.find_component_by_type(render.RenderBodyComponent)
    surface.render_shapes[0].material.base_color_texture = _veneer()
    for shape in surface.render_shapes:
        shape.material.base_color = [0.475, 0.402, 0.312, 1]
        shape.material.roughness = 0.82
    # Mount the two arms behind the work surface, on a separate plinth.
    builder = scene.create_actor_builder()
    builder.set_physx_body_type("static")
    builder.set_initial_pose(sapien.Pose([0, -0.635, altitude - 0.05]))
    half = [1.125, 0.285, 0.05]
    builder.add_box_collision(half_size=half)
    builder.add_box_visual(half_size=half, material=_material((0.105, 0.14, 0.181)))
    builder.build(name="mount")
    deck = scene.create_actor_builder()
    deck.set_physx_body_type("static")
    slat = _material((0.046, 0.072, 0.092), 0.44, 0.18)
    for k in range(16):
        deck.add_box_visual(
            pose=sapien.Pose([0, -0.36 - 0.032 * k, altitude + 0.0002]),
            half_size=[1.12, 0.002, 0.00015],
            material=slat,
        )
    flange = _material((0.17, 0.23, 0.29), 0.27, 0.47)
    for x in (-0.215, 0.215):
        deck.add_box_visual(
            pose=sapien.Pose([x, -0.654, altitude + 0.005]),
            half_size=[0.106, 0.11, 0.005],
            material=flange,
        )
    deck.set_initial_pose(sapien.Pose())
    deck.build(name="mount finish")
    backdrop = scene.create_actor_builder()
    backdrop.set_physx_body_type("static")
    backdrop.add_box_visual(half_size=[1.8, 0.028, 1.1], material=slat)
    backdrop.set_initial_pose(sapien.Pose([0, -0.93, 1.01]))
    backdrop.build(name="backdrop")


def polish(entity, half, color):
    # Keep native mass and contacts. The model sees slightly radiused edges.
    entity.remove_component(entity.find_component_by_type(render.RenderBodyComponent))
    shell = render.RenderBodyComponent()
    shell.attach(_rounded([half] * 3, 0.0013, _material(color, 0.46)))
    entity.add_component(shell)


def _veneer():
    # Seeded relief in the surface material, never composited into camera pixels.
    import cv2

    cv2.setNumThreads(1)
    height, width = 768, 1536
    rng = np.random.default_rng(390)

    def noise(h, w):
        return cv2.resize(
            rng.normal(size=(h, w)), (width, height), interpolation=cv2.INTER_CUBIC
        )

    y = np.arange(height)[:, None]
    bands = y + 9 * noise(4, 4) + 2 * noise(14, 6)
    grain = (
        0.024 * np.sin(bands * 0.73)
        + 0.036 * noise(420, 12)
        + 0.022 * noise(156, 6)
        + 0.013 * noise(655, 550)
    )
    rgb = (0.74 + 1.2 * grain).clip(0.48, 1.0)
    texture = np.full((height, width, 4), 255, np.uint8)
    texture[:, :, :3] = (np.array([205, 165, 126]) * rgb[:, :, None]).astype(np.uint8)
    return render.RenderTexture2D(texture, "R8G8B8A8Unorm", mipmap_levels=4)


def can_finish(entity):
    # Different bands share the single, native cylindrical collision body.
    entity.remove_component(entity.find_component_by_type(render.RenderBodyComponent))
    shell = render.RenderBodyComponent()
    metal = _material((0.68, 0.71, 0.74), 0.28, 0.51)
    purple = _material((0.34, 0.088, 0.63), 0.34)
    for offset, half, color in (
        (-0.024, 0.001, metal),
        (-0.018, 0.005, purple),
        (-0.012, 0.001, metal),
        (0.006, 0.017, purple),
        (0.024, 0.001, metal),
    ):
        layer = render.RenderShapeCylinder(0.022, half, color)
        layer.local_pose = sapien.Pose([offset, 0, 0])
        shell.attach(layer)
    entity.add_component(shell)
