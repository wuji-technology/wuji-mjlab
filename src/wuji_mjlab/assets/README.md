# WUJI MJLab Assets

- [robots/wuji_hand/](robots/wuji_hand/): lazy-loaded right-hand WUJI Hand 1
  robot configuration. `wuji_hand_cfg` reads
  `hand/body-with-soft/mjcf/right_simplified.xml` and its meshes from the
  [robots/wuji-description submodule](robots/wuji-description) and applies
  the task edits at load time: simulation options, contact defaults,
  collision geom names, fingertip sites and palm contact excludes.
  The submodule is not fetched by default; before training, deploying or
  testing WUJI Hand 1, run
  `git submodule update --init src/wuji_mjlab/assets/robots/wuji-description`.
- [robots/wuji_hand2/](robots/wuji_hand2/): lazy-loaded WUJI Hand 2
  configuration for the glove model `mjcf/right_with_glove.xml`, used by
  `WujiHand2_Reorient` and `WujiHand2_PenSpin` through
  `wuji_hand2_cfg.get_wuji_hand2_cfg`. The MJCF and meshes come from the
  [wuji-hand2-2-description](https://pypi.org/project/wuji-hand2-2-description/2026.12.21/)
  PyPI package directory `wuji_hand2_2_description.root()`, located by
  `description.glove_xml_path` (MIT license, Copyright (c) 2025 Wuji
  Technology). [description.py](robots/wuji_hand2/description.py) holds the only
  loader, `load_hand2_spec`: it drops the wrist IMU sensors and all materials,
  maps upstream names to task names with `WUJI_HAND2_TASK_NAMES_BY_SIDE`,
  removes `{side}_mount_col` by default (`strip_mount_collision=True`; pass
  `strip_mount_collision=False` to keep the wrist mount collider, as PenSpin
  does), and keeps every vendor contact exclude. With the
  default `root="mount"` the upstream mount remains the kinematic root with its
  display geom, and the reorient rig attaches the jig and wrist tag to it; with
  `root="palm"`, which PenSpin uses, the palm is the root body and the mount
  hangs off it.
  [palm_hull.py](robots/wuji_hand2/palm_hull.py) merges the seven palm
  cover collision meshes into one convex hull for both Reorient and PenSpin.
  The [deploy asset loader](../../../deploy/reorient/wuji_reorient_deploy/repo_assets.py)
  loads `description.py` by file path, keeping model preparation dependent only
  on `mujoco`, `numpy`, `wuji_hand2_2_description` and the standard library,
  without importing the training stack.
  Hand 1 deployment reads the submodule model and applies its task edits in the
  dependency-light deploy loader.
- [objects/wuji_hand2_jig/](objects/wuji_hand2_jig/): shared WUJI Hand 2
  calibration jig table mesh (`jig_table.STL`) and fitted 5-box collision
  approximation (`attach_hand2_jig_table(..., enable_collision=...)`), attached
  to the mount visual-only in Reorient and with collisions enabled in PenSpin.
- `objects/inhand_object/`: in-hand manipulation objects used by the reorient task.
