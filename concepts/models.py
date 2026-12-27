"""Concept envelopes in millimetres, +X forward, +Z up."""
from pathlib import Path
from itertools import product

import numpy as np
import trimesh as tm
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull

OUT = Path(__file__).parent
ICE, INK, RED, BLUE = "dbe6ee", "34455c", "ff6038", "16bcbd"
ANGLES = np.linspace(0, 2*np.pi, 40, endpoint=False)


def add(scene, name, mesh, color):
    mesh.visual.face_colors = list(bytes.fromhex(color)) + [255]
    scene.add_geometry(mesh, node_name=name, geom_name=name)


def loft(*sections):
    return tm.convex.convex_hull(np.vstack(sections))


def ring(x, ry, rz, y=0, z=0):
    return np.array([(x, y+ry*np.cos(a), z+rz*np.sin(a)) for a in ANGLES])


def body(scene, length, accent):
    half = length/2
    hull = loft(ring(-half, 16, 16), ring(-120, 56, 48), ring(95, 56, 48),
                ring(half*.79, 34, 32), ring(half*.95, 16, 15), ring(half, 3, 3))
    add(scene, "Shell", hull, ICE)
    add(scene, "Hatch", loft(ring(-90, 6, 4, z=43), ring(35, 34, 16, z=40),
                             ring(117, 17, 8, z=42)), INK)
    add(scene, "Band", loft(ring(-105, 57, 49), ring(-84, 57, 49)), accent)
    planes = ConvexHull(hull.vertices).equations
    for name, size, center, color in [
        ("ROCK_5B_bay", (110, 85, 35), (30, 0, 8), BLUE),
        ("Battery_bay", (120, 65, 48), (-94, 0, 0), RED),
        ("Flight_controller", (38, 38, 12), (30, 0, -23), INK),
    ]:
        box = tm.creation.box(size).apply_translation(center)
        assert np.max(box.vertices @ planes[:, :3].T + planes[:, 3]) < -1
        add(scene, name, box, color)


def rotor(scene, tag, x, y, z, radius, phase, accent, direction):
    def hub(name, start, end, r1, r2, color):
        add(scene, tag+name, loft(ring(x+direction*start, r1, r1, y, z),
                                  ring(x+direction*end, r2, r2, y, z)), color)
    hub("Motor", -65, -12, 15, 22, INK)
    hub("Rim", -20, -9, 23, 23, accent)
    hub("Spinner", -10, 21, 16, 3, ICE)
    for i in range(2):
        angle = phase+i*np.pi
        blade = loft(*[[(x+dx, r, w+offset) for dx, w in product((-2, 2), (-b, b))]
                       for r, b, offset in [(5, 5, 0), (.55*radius, 10, 3),
                                            (radius-2, 4, -8)]])
        blade.apply_transform(tm.transformations.rotation_matrix(angle, [1, 0, 0]))
        assert np.linalg.norm(blade.vertices[:, 1:], axis=1).max() <= radius
        add(scene, tag+f"Blade{i}", blade.apply_translation([0, y, z]), INK)


def quad():
    scene = tm.Scene()
    body(scene, 490, RED)
    pitch, radius = 260, 108
    assert pitch > 2*radius and pitch/np.sqrt(2) > radius+57
    for i, (sy, sz) in enumerate(product((-1, 1), repeat=2)):
        y, z = sy*pitch/2, sz*pitch/2
        arm = loft(*[[(x, y*t+w, z*t-sy*sz*w)
                      for x, w in product((a, b), (-6, 6))]
                     for t, a, b in [(.18, -55, 75), (1, 49, 91)]])
        add(scene, f"Arm{i}", arm, ICE)
        rotor(scene, f"Q{i}_", 115, y, z, radius, sy*sz*.38, RED, 1)
    return scene


def wing():
    scene = tm.Scene()
    body(scene, 700, BLUE)
    for s in (-1, 1):
        def section(t):
            chord = 330-250*t
            return [(170-365*t+chord*(np.cos(a)-1)/2, s*550*t,
                     -10+30*t+chord*.05*np.sin(a)) for a in ANGLES]
        for i, (a, b, color) in enumerate([(0, .78, ICE), (.78, .85, BLUE), (.85, 1, INK)]):
            add(scene, f"Wing{s}_{i}", loft(section(a), section(b)), color)
        fin = loft(*[[(x, s*y+w, z) for x, w in product((a, b), (-3, 3))]
                     for y, z, a, b in [(360, 7, -222, -105), (397, 125, -248, -204)]])
        add(scene, f"Fin{s}", fin, INK)
    rotor(scene, "P_", -400, 0, 0, 138, .48, BLUE, -1)
    return scene


def export(scene, name):
    model = scene.copy()
    model.apply_transform(tm.transformations.rotation_matrix(-np.pi/2, [1, 0, 0]))
    model = model.scaled(.001)
    path = OUT / (name+".glb")
    model.export(path)
    check = tm.load_scene(path)
    assert set(check.graph.nodes_geometry) == set(scene.graph.nodes_geometry)
    assert all(m.is_volume for m in check.geometry.values())
    np.testing.assert_allclose(check.extents, scene.extents[[0, 2, 1]]*.001, atol=1e-6)


def view(scene, eye, width, height):
    """Orthographic preview with per-pixel depth for overlapping parts."""
    eye = tm.unitize(eye)
    right = tm.unitize(np.cross(eye, [0, 0, 1]))
    axes = np.array([right, np.cross(eye, right), eye]).T
    mesh = scene.to_geometry()
    points = mesh.vertices @ axes
    points -= (points.min(0)+points.max(0))/2
    points *= .94*min([width, height]/np.ptp(points[:, :2], axis=0))
    points += [width/2, height/2, 0]
    pixels = np.full((height, width, 3), [235, 241, 246], dtype=np.uint8)
    depth = np.full((height, width), -np.inf)
    for tri, normal, color in zip(points[mesh.faces], mesh.face_normals, mesh.visual.face_colors):
        if normal @ eye <= 1e-7:
            continue
        x, y = tri[:, :2].min(0).astype(int)
        X, Y = tri[:, :2].max(0).astype(int)+1
        j, i = np.mgrid[y:Y, x:X]
        a, b, c = tri
        u, v = b-a, c-a
        det = u[0]*v[1]-u[1]*v[0]
        p = ((i-a[0])*v[1]-(j-a[1])*v[0])/det
        q = ((j-a[1])*u[0]-(i-a[0])*u[1])/det
        z = a[2]+p*u[2]+q*v[2]
        region = depth[y:Y, x:X]
        mask = (p >= 0) & (q >= 0) & (p+q <= 1) & (z > region)
        region[mask] = z[mask]
        shade = .67+.35*(normal @ [.45, -.35, .82])
        pixels[y:Y, x:X][mask] = np.clip(color[:3]*shade, 0, 255)
    return Image.fromarray(pixels)


if __name__ == "__main__":
    poster = Image.new("RGB", (1600, 810), "#ebf1f6")
    draw = ImageDraw.Draw(poster)
    for i, (scene, name, title, label, color) in enumerate([
        (quad(), "quad-x", "01   Квад X", "4 электромотора   /   корпус 490 мм", RED),
        (wing(), "wing", "02   Стрела", "Толкающий винт   /   размах 1100 мм", BLUE),
    ]):
        export(scene, name)
        x = 800*i
        draw.rectangle((x+36, 35, x+45, 111), "#"+color)
        draw.text((x+65, 26), title, "#18293d", ImageFont.truetype("DejaVuSans-Bold.ttf", 40))
        draw.text((x+66, 84), label, "#40516a", ImageFont.truetype("DejaVuSans.ttf", 23))
        poster.paste(view(scene, [.85, -1, .72], 1560, 940).resize((780, 470)), (x+10, 130))
        for k, eye in enumerate(([1, 0, 0], [0, -1, .001], [0, -.001, 1])):
            poster.paste(view(scene, eye, 480, 320).resize((240, 160)), (x+25+255*k, 625))
    draw.line((800, 32, 800, 780), "#c1cfd9", 2)
    poster.save(OUT/"concepts.png")
