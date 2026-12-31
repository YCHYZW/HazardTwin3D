"""Restore authored appearance and hidden grouping roots in preheld scenes."""
import numpy as np
from scipy.spatial.transform import Rotation
from .io import write_json


def restore_scene_appearance(og, env, resolved, output_dir):
    import torch
    import imageio.v2 as imageio
    from .physical_evidence import hide_visual_roots
    hidden=hide_visual_roots(env,resolved)
    write_json(output_dir/'hidden_visual_roots.json',hidden)
    material_reports = []
    for object_name, appearance in resolved.get("material_bindings", {}).items():
        obj = env.scene.object_registry("name", object_name)
        if obj is None:
            raise RuntimeError(f"compiled object '{object_name}' was not loaded")
        if appearance.get("surface_shader") is not None:
            if appearance["surface_shader"] != "clear_plastic":
                raise ValueError("Unsupported surface shader: " + str(appearance["surface_shader"]))
            # The dataset VRay shader does not implement its refraction map.
            # Use the simulator's transparent material on the existing visual
            # meshes; collision geometry and physical properties stay intact.
            from omnigibson.utils.render_utils import make_glass
            make_glass(obj)
            material_reports.append({"object_id": object_name, "status": "applied",
                                     "material_type": "OmniGlass", "surface_shader": "clear_plastic"})
            continue
        for material in obj.materials:
            if material.mtl_name == "OmniGibsonVRayMtl":
                # Native BEHAVIOR assets use texture-driven VRay materials.
                # Assigning OmniPBR properties either fails or has no shader effect.
                from pxr import Sdf
                import numpy as np
                texture_dir = output_dir / "material_overrides"
                texture_dir.mkdir(exist_ok=True)
                from .render_policy import vray_texture_levels, material_tint
                for shader_input, level in vray_texture_levels(appearance):
                    path = texture_dir / f"constant_{level}.png"
                    if not path.exists():
                        imageio.imwrite(path, np.full((2, 2, 3), level, dtype=np.uint8))
                    material.set_input(inp=shader_input, val=Sdf.AssetPath(str(path)))
                if not appearance.get('preserve_native_diffuse', False):
                    material.albedo_add = 0.0
                elif 'native_albedo_add' in appearance:
                    material.albedo_add = float(appearance['native_albedo_add'])
                material.diffuse_tint = torch.tensor(material_tint(appearance, material.diffuse_tint), dtype=torch.float32)
            else:
                from .render_policy import apply_non_vray_appearance
                report = apply_non_vray_appearance(material, appearance,
                    lambda values: torch.tensor(values, dtype=torch.float32))
                material_reports.append({'object_id': object_name, **report})
    write_json(output_dir / 'material_overrides.json', material_reports)
