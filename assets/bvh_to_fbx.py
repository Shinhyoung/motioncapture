"""Blender-side script: import a BVH and export it as FBX.

Run with:
    blender --background --python assets/bvh_to_fbx.py -- <input.bvh> <output.fbx>
"""
import sys

import bpy


def main() -> None:
    argv = sys.argv
    if "--" not in argv:
        print("ERROR: Missing '--' separator before script args.")
        sys.exit(1)
    args = argv[argv.index("--") + 1:]
    if len(args) < 2:
        print("Usage: blender --background --python bvh_to_fbx.py -- <in.bvh> <out.fbx>")
        sys.exit(1)
    bvh_in, fbx_out = args[0], args[1]

    bpy.ops.wm.read_factory_settings(use_empty=True)

    bpy.ops.import_anim.bvh(
        filepath=bvh_in,
        axis_forward="-Z",
        axis_up="Y",
        update_scene_fps=True,
        update_scene_duration=True,
    )

    bpy.ops.export_scene.fbx(
        filepath=fbx_out,
        use_selection=False,
        apply_unit_scale=True,
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_force_startend_keying=True,
        add_leaf_bones=False,
        axis_forward="-Z",
        axis_up="Y",
    )

    print(f"FBX export complete: {fbx_out}")


if __name__ == "__main__":
    main()
