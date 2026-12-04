# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     default_lexer: ipython3
#     formats: ipynb,py:percent
#     root_level_metadata_filter: -title,-exports,-parts,-kind,-date
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: miep (3.13.x)
#     language: python
#     name: python3
# ---

# %%
# 3D Riemann surface Re{x}(n, kappa) of the three poles around the EP3
# (l=12, eta_1, beta_1), rendered with Blender (bpy) for Fig. 1. Writes the
# render and the Blender scene to out/riemann_surface/.
from itertools import permutations
from pathlib import Path

import bpy
import numpy as np
import trimesh
from joblib import Parallel, delayed
from matplotlib import colormaps
from mathutils import Vector
from mie import domain_mask, find_EPs, mie_poles

folder = Path(__file__).parent.resolve() if '__file__' in globals() else Path.cwd()
out_folder = folder / "out" / "riemann_surface"
out_folder.mkdir(parents=True, exist_ok=True)

# %%
l = 12
idx_ep, _, x_ep = find_EPs([l])[3][l][0, 0]
n0, kappa0 = idx_ep.real, idx_ep.imag

# Poles on a grid of refractive indices around the EP3, denser close to it
k0s = (np.linspace(0.1, 18, 31)[:, None] + np.linspace(-6, 0, 5)[None, :]*1j).flatten()
ext = 0.1**(1/3)
ns = np.linspace(-ext, +ext, 61)**3 + n0
kappas = np.linspace(-ext, +ext, 65)**3 + kappa0

pss = Parallel(n_jobs=-1)(
    delayed(mie_poles)(n1, kappa1, l=l, k0s=k0s, domain=[0-6j, 15+0.1j]) for n1 in ns for kappa1 in kappas
)

# %%
# Mesh: one sheet per pole, connected locally without imposing a branch cut
Z_SCALE = 0.10
EP_MERGE_TOLERANCE = 0.002
EP3_domain = np.array([8-5.5j, 12-1j])

# The three poles closest to the EP3 at every grid point
poles = np.full((len(ns), len(kappas), 3), np.nan + 1j * np.nan)
for i_n in range(len(ns)):
    for i_k in range(len(kappas)):
        ps = pss[i_k + i_n * len(kappas)]
        ps = ps[domain_mask(EP3_domain, ps)]
        if len(ps) >= 3:
            poles[i_n, i_k] = ps[np.argsort(np.abs(ps - x_ep))[:3]]

finite_poles = poles[np.isfinite(poles)]
coordinate_scales = np.array([np.ptp(ns), np.ptp(kappas), np.ptp(finite_poles.real)])
ep_vertex = np.array([n0, kappa0, x_ep.real])
PERMS = np.array(list(permutations(range(3))))

def order_cell(a, b, c, d):
    """Permute the poles at the corners b, c, d of a grid cell

        c ---- d
        |      |
        a ---- b

    to match those at a, minimizing the complex pole distances along the edges
    (and, with lower weight, along the diagonals)."""
    B, C, D = b[PERMS], c[PERMS], d[PERMS]
    def sq(u, v):
        return np.sum(np.abs(u - v)**2, axis=-1)
    # cost[i, j, k] for the permutations i of b, j of c and k of d
    cost = (
        sq(a, B)[:, None, None] + sq(a, C)[None, :, None]
        + sq(B[:, None], D[None])[:, None, :] + sq(C[:, None], D[None])[None, :, :]
        + 0.25 * sq(a, D)[None, None, :] + 0.25 * sq(B[:, None], C[None])[:, :, None]
    )
    i, j, k = np.unravel_index(np.argmin(cost), cost.shape)
    return a, B[i], C[j], D[k]

vertices, vertex_poles, faces = [], [], []

def append_triangle(items):
    """Append one triangle of (position, pole) pairs, collapsing points within
    the (normalized) merge tolerance onto the EP3 and skipping degenerate ones."""
    tri = []
    for vertex, pole in items:
        if np.linalg.norm((vertex - ep_vertex) / coordinate_scales) < EP_MERGE_TOLERANCE:
            vertex, pole = ep_vertex.copy(), x_ep
        tri.append((vertex, pole))
    v0, v1, v2 = (v for v, _ in tri)
    edge_scale = max(np.linalg.norm(v1 - v0), np.linalg.norm(v2 - v0), np.linalg.norm(v2 - v1), 1.0)
    if np.linalg.norm(np.cross(v1 - v0, v2 - v0)) <= 1e-12 * edge_scale**2:
        return
    faces.append((len(vertices), len(vertices) + 1, len(vertices) + 2))
    for vertex, pole in tri:
        vertices.append(vertex)
        vertex_poles.append(pole)

for i_n in range(len(ns) - 1):
    for i_k in range(len(kappas) - 1):
        corners = [poles[i_n, i_k], poles[i_n + 1, i_k], poles[i_n, i_k + 1], poles[i_n + 1, i_k + 1]]
        if not np.all(np.isfinite(corners)):
            continue
        a, b, c, d = order_cell(*corners)
        for sheet in range(3):
            va = (np.array([ns[i_n], kappas[i_k], a[sheet].real]), a[sheet])
            vb = (np.array([ns[i_n + 1], kappas[i_k], b[sheet].real]), b[sheet])
            vc = (np.array([ns[i_n], kappas[i_k + 1], c[sheet].real]), c[sheet])
            vd = (np.array([ns[i_n + 1], kappas[i_k + 1], d[sheet].real]), d[sheet])
            append_triangle((va, vb, vd))
            append_triangle((va, vd, vc))

vertices = np.asarray(vertices)
faces = np.asarray(faces)

# Twilight color of the phase of x - x_EP3: one full cycle after returning to
# the original sheet. The phase is undefined at the EP3 itself.
delta_x = np.asarray(vertex_poles) - x_ep
vertex_colors = np.rint(255 * colormaps["twilight"](np.mod(np.angle(delta_x), 2*np.pi) / (2*np.pi))).astype(np.uint8)
vertex_colors[np.abs(delta_x) <= 1e-12] = [180, 180, 180, 255]

# Weld identical position/color pairs (including the common EP3 vertex)
_, unique_indices, inverse = np.unique(
    np.column_stack((vertices, vertex_colors)), axis=0, return_index=True, return_inverse=True
)
vertices = vertices[unique_indices]
vertex_colors = vertex_colors[unique_indices]
faces = inverse.ravel()[faces]
faces = faces[[len(set(face)) == 3 for face in faces]]

vertices[:, 2] = ep_vertex[2] + Z_SCALE * (vertices[:, 2] - ep_vertex[2])

mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors, process=False)
mesh.remove_unreferenced_vertices()
mesh.fix_normals()
print(f"Vertices: {len(mesh.vertices):,}, triangles: {len(mesh.faces):,}")

# %%
# Blender scene
AXIS_LABELS = ("n", "κ", "Re{x}")
AXIS_COLORS = (
    (0.80, 0.10, 0.10, 1.0),  # n
    (0.10, 0.60, 0.15, 1.0),  # kappa
    (0.10, 0.25, 0.90, 1.0),  # Re{x}
)

def make_material(name, color):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    material.use_backface_culling = False
    material.diffuse_color = color
    bsdf = material.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = 0.5
    bsdf.inputs["Emission Color"].default_value = color
    bsdf.inputs["Emission Strength"].default_value = 0.1
    return material

def add_between(primitive, name, start, end, material, **kwargs):
    """Add a cylinder or cone primitive spanning from start to end."""
    start, end = Vector(start), Vector(end)
    direction = end - start
    primitive(vertices=32, depth=direction.length, location=(start + end) / 2, **kwargs)
    obj = bpy.context.object
    obj.name = name
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = direction.to_track_quat("Z", "Y")
    obj.data.materials.append(material)

def add_axis(name, start, vector, color, radius):
    """Arrow from start along vector, returns its tip."""
    end = start + vector
    shaft_end = end - 0.08 * vector
    material = make_material(f"{name}_material", color)
    add_between(bpy.ops.mesh.primitive_cylinder_add, f"{name}_shaft", start, shaft_end, material, radius=radius)
    add_between(bpy.ops.mesh.primitive_cone_add, f"{name}_head", shaft_end, end, material, radius1=2.7 * radius, radius2=0.0)
    return end

def add_text(text, location, size, color, facing):
    curve = bpy.data.curves.new(f"{text}_curve", type="FONT")
    curve.body = text
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    curve.size = size
    curve.extrude = 0.01 * size
    obj = bpy.data.objects.new(f"{text}_label", curve)
    obj.location = location
    # Font objects face along their local +Z direction
    obj.rotation_euler = (Vector(facing) - obj.location).to_track_quat("Z", "Y").to_euler()
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(make_material(f"{text}_label_material", color))

def add_area_light(name, location, energy, size, target):
    light_data = bpy.data.lights.new(name, type="AREA")
    light_data.energy = energy
    light_data.shape = "DISK"
    light_data.size = size
    light = bpy.data.objects.new(name, light_data)
    light.location = location
    light.rotation_euler = (Vector(target) - light.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(light)

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)

# Surface with per-vertex colors
vertices = np.asarray(mesh.vertices)
blender_mesh = bpy.data.meshes.new("EP3_mesh")
blender_mesh.from_pydata(vertices.tolist(), [], np.asarray(mesh.faces).tolist())
blender_mesh.update()
surface = bpy.data.objects.new("EP3 Riemann surface", blender_mesh)
bpy.context.collection.objects.link(surface)

color_attribute = blender_mesh.color_attributes.new(name="RiemannColor", type="FLOAT_COLOR", domain="POINT")
for item, rgba in zip(color_attribute.data, np.asarray(mesh.visual.vertex_colors) / 255):
    item.color = tuple(rgba)

surface_material = bpy.data.materials.new("Twilight surface")
surface_material.use_nodes = True
surface_material.use_backface_culling = False  # render both sides
nodes = surface_material.node_tree.nodes
links = surface_material.node_tree.links
nodes.clear()
output = nodes.new("ShaderNodeOutputMaterial")
shader = nodes.new("ShaderNodeBsdfPrincipled")
attribute = nodes.new("ShaderNodeAttribute")
attribute.attribute_name = "RiemannColor"
shader.inputs["Roughness"].default_value = 0.5
shader.inputs["Metallic"].default_value = 0.0
shader.inputs["Emission Strength"].default_value = 0.1
links.new(attribute.outputs["Color"], shader.inputs["Base Color"])
links.new(attribute.outputs["Color"], shader.inputs["Emission Color"])
links.new(attribute.outputs["Alpha"], shader.inputs["Alpha"])
links.new(shader.outputs["BSDF"], output.inputs["Surface"])
surface.data.materials.append(surface_material)
for polygon in surface.data.polygons:
    polygon.use_smooth = True

# Coordinate axes
bounds_min, bounds_max = vertices.min(axis=0), vertices.max(axis=0)
data_range = bounds_max - bounds_min
scene_size = np.linalg.norm(data_range)
center = 0.5 * (bounds_min + bounds_max)

axis_origin = bounds_min - 0.08 * data_range
axis_vectors = np.diag(0.6 * data_range * np.array([1, 1, 2]))
axis_endpoints = [
    add_axis(f"{name}_axis", axis_origin, axis_vectors[i], AXIS_COLORS[i], radius=0.004 * scene_size)
    for i, name in enumerate(("n", "kappa", "real_x"))
]

# Orthographic camera
camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
bpy.context.collection.objects.link(camera)
camera.location = center + scene_size * np.array([1.30*1.2, -1.55*1.2, 0.7])
camera.data.type = "ORTHO"
camera.data.ortho_scale = 1.35 * scene_size
camera.rotation_euler = (Vector(center) - camera.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.scene.camera = camera

for i, text in enumerate(AXIS_LABELS):
    direction = axis_vectors[i] / np.linalg.norm(axis_vectors[i])
    add_text(text, axis_endpoints[i] + 0.045 * scene_size * direction, 0.045 * scene_size, AXIS_COLORS[i], camera.location)

# Lighting
world = bpy.context.scene.world or bpy.data.worlds.new("World")
bpy.context.scene.world = world
world.use_nodes = True
background = world.node_tree.nodes["Background"]
background.inputs["Color"].default_value = (0.025, 0.025, 0.025, 1.0)
background.inputs["Strength"].default_value = 0.4
add_area_light("Key light", center + scene_size * np.array([1.0, -1.2, 1.5]), energy=2, size=0.8 * scene_size, target=center)
add_area_light("Fill light", center + scene_size * np.array([-1.0, 0.8, 0.6]), energy=2, size=2.0 * scene_size, target=center)

# %%
# Render with a transparent background, to be composed into Fig. 1
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.render.resolution_x = 1400
scene.render.resolution_y = 2000
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(out_folder / "EP3_Riemann_surface.png")

bpy.ops.wm.save_as_mainfile(filepath=str(out_folder / "EP3_Riemann_surface.blend"))
bpy.ops.render.render(write_still=True)
