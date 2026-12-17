"""Number labels of the numbered goal, made when the scene is spawned.

A label is a unit square with a texture of one numeral; whoever attaches it sets its size. The textures are drawn
into a temporary directory that lasts as long as the process, so the task ships no image or USD files for them. A
label is render-only: it has no rigid body and no collider. Z is its normal and Y is the text's up.
"""

import functools
import tempfile
from pathlib import Path

TEXTURE_SIZE = 256
"""Side of a label's texture [px]."""
FONT_SIZE = 260
"""Size of the numeral's font in the texture [px]."""


@functools.cache
def _texture_directory() -> tempfile.TemporaryDirectory:
    # Each process draws its own textures, so the ranks of a multi-GPU run never write the same file.
    return tempfile.TemporaryDirectory(prefix="active_gaze_numbers_")


@functools.cache
def number_texture(number: int) -> Path:
    """Draw ``number`` in black on white, once per process, and return the image's path."""
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont

    # DejaVu Sans Bold ships with Matplotlib, which Isaac Lab depends on, so the numeral is the same on every machine.
    font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
    face = ImageFont.truetype(str(font), FONT_SIZE)
    image = Image.new("RGB", (TEXTURE_SIZE, TEXTURE_SIZE), "white")
    draw = ImageDraw.Draw(image)
    text = str(number)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=face)
    # Center the numeral's box: its ink vertically, its advance horizontally.
    draw.text(((TEXTURE_SIZE - right - left) / 2, (TEXTURE_SIZE - bottom - top) / 2), text, font=face, fill="black")
    path = Path(_texture_directory().name) / f"number_{number}.png"
    image.save(path)
    return path


def attach_number_label(stage, path: str, number: int, position, size: float, rotation_deg: float = 0.0):
    """Define a label that shows ``number`` at ``path``.

    Args:
        stage: The USD stage.
        path: Prim path of the label.
        number: The numeral to show.
        position: Center of the label in its parent's frame [m].
        size: Side of the label [m].
        rotation_deg: Turn of the label about its normal [deg].
    """
    from pxr import Sdf, UsdGeom, UsdShade

    label = UsdGeom.Xform.Define(stage, path)
    label.AddTranslateOp().Set(position)
    label.AddRotateZOp().Set(rotation_deg)
    label.AddScaleOp().Set((size, size, size))
    mesh = UsdGeom.Mesh.Define(stage, f"{path}/Decal")
    mesh.CreatePointsAttr([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(False)
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    material = UsdShade.Material.Define(stage, f"{path}/Looks/Ink")
    shader = UsdShade.Shader.Define(stage, f"{path}/Looks/Ink/Shader")
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    out.SetRenderType("material")
    material.CreateSurfaceOutput("mdl").ConnectToSource(out)
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(number_texture(number))))
    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set((1, 1, 1))
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.85)
    shader.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(0.05)
    shader.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(False)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
