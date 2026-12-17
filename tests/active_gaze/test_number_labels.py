"""Number labels made at spawn time: their textures and their USD prims."""

import numpy as np
import pytest
from PIL import Image

from isaaclab_tutorial.active_gaze.number_labels import TEXTURE_SIZE, attach_number_label, number_texture


def test_textures_show_four_distinct_numerals_inside_a_white_margin():
    images = [np.asarray(Image.open(number_texture(number)).convert("L")) for number in range(1, 5)]
    for image in images:
        assert image.shape == (TEXTURE_SIZE, TEXTURE_SIZE)
        rows, columns = np.nonzero(image < 128)
        # Black ink that fills most of the height, vertically centered, with a white margin on every side.
        assert rows.max() - rows.min() > 0.6 * TEXTURE_SIZE
        assert abs(rows.min() + rows.max() - (TEXTURE_SIZE - 1)) <= 1
        margin = TEXTURE_SIZE // 16
        assert min(rows.min(), columns.min()) >= margin
        assert max(rows.max(), columns.max()) < TEXTURE_SIZE - margin
        border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
        assert (border == 255).all()
    for i, image in enumerate(images):
        for other in images[i + 1 :]:
            assert (image != other).mean() > 0.05


def test_label_is_a_render_only_square_of_the_requested_size():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateInMemory()
    attach_number_label(stage, "/Vial/Number", 3, (0.1, 0.2, 0.3), 0.022, 90.0)

    label = stage.GetPrimAtPath("/Vial/Number")
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(label).ComputeAlignedRange()
    assert np.allclose(box.GetSize(), (0.022, 0.022, 0), atol=1e-9)
    assert np.allclose(box.GetMidpoint(), (0.1, 0.2, 0.3), atol=1e-9)
    physics = (UsdPhysics.CollisionAPI, UsdPhysics.RigidBodyAPI)
    assert not any(prim.HasAPI(api) for prim in Usd.PrimRange(label) for api in physics)
    material = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/Vial/Number/Decal")).GetDirectBinding()
    shader = UsdShade.Shader(stage.GetPrimAtPath(f"{material.GetMaterialPath()}/Shader"))
    assert shader.GetInput("diffuse_texture").Get().path == str(number_texture(3))
