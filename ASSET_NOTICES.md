# USD asset notices

Robot and workshop USD assets used by the tutorial and their license files.
The repository's Apache-2.0 code license does not replace asset-specific terms.

**MicroDuck mesh geometry and converted mesh adaptations are licensed under
CC BY-NC-SA 4.0**, with attribution, noncommercial, and share-alike requirements.
Commercial use requires separate permission from the applicable rights holders.
See the [full MicroDuck license](licenses/microduck-license.txt).

Hosted asset paths below are relative to Isaac Lab's configured asset roots.
The source links record the hosted license copies checked for the Isaac 6.3
asset root used by Isaac Lab 3.1; a custom asset root or replacement asset may
carry different terms.

## SO-101 vial placement

| Asset | Location | License / notice |
| --- | --- | --- |
| TheRobotStudio SO-101 follower, including its selected robot, sensor, and physics variants | [ISAAC_NUCLEUS_DIR/Robots_Multiphysics/RobotStudio/so101_new_calib_SysID/so101_new_calib.usda](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Robots_Multiphysics/RobotStudio/so101_new_calib_SysID/so101_new_calib.usda) | [Apache-2.0](licenses/so101-license.txt) |
| Workshop desk | `src/isaaclab_tutorial/assets/workshop/desk.usda` | [Apache-2.0](licenses/workshop-desk-license.txt) |
| Workshop rack | `src/isaaclab_tutorial/assets/workshop/rack.usda` and its referenced `rack_simple.usda` | [Apache-2.0](licenses/workshop-rack-license.txt) |
| Workshop vial and camera variant | `src/isaaclab_tutorial/assets/workshop/vial.usda`, `vial_opaque.usda`, and `vial_labeled.usda` | [Apache-2.0](licenses/workshop-vial-license.txt) |

The support pad, lights, and camera configuration are authored procedurally by
the tutorial; they do not introduce additional external asset files. The rack
and vial entries include the referenced layers and the tracked workshop variants.

## MicroDuck locomotion

| Asset | Location | License / notice |
| --- | --- | --- |
| Pollen Robotics MicroDuck walking robot | [ISAACLAB_NUCLEUS_DIR/Robots/PollenRobotics/MicroDuck/microduck_walk.usd](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/IsaacLab/Robots/PollenRobotics/MicroDuck/microduck_walk.usd) | [Apache-2.0 descriptions / CC BY-NC-SA 4.0 geometry](licenses/microduck-license.txt) |
| MicroDuck walking robot with gearbox backlash | [ISAACLAB_NUCLEUS_DIR/Robots/PollenRobotics/MicroDuck/microduck_walk_backlash.usd](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/IsaacLab/Robots/PollenRobotics/MicroDuck/microduck_walk_backlash.usd) | [Apache-2.0 descriptions / CC BY-NC-SA 4.0 geometry](licenses/microduck-license.txt) |

MicroDuck derives from [Pollen Robotics' models](https://github.com/pollen-robotics/microduck_rl).
NVIDIA converted the MJCF robot asset to USD for Isaac Lab. The meshes and
converted mesh adaptations retain CC BY-NC-SA 4.0 terms. The MJCF descriptions,
export configurations, and Onshape part metadata carry Apache-2.0 terms as
specified in the asset's license. Preserve the upstream attribution and
notices, identify modifications, and follow the share-alike requirements when
distributing adapted geometry. Neither Apache-2.0 tutorial code nor BSD-3-Clause
Isaac Lab adaptations replace these asset terms.

## License sources

The license texts in `licenses/` are preserved from these sources:

- **SO-101:** [LICENSE alongside the hosted robot](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Robots_Multiphysics/RobotStudio/so101_new_calib_SysID/LICENSE).
- **Workshop desk, rack, and vial:** the existing [workshop LICENSE](src/isaaclab_tutorial/assets/workshop/LICENSE), retained beside the assets. Each root-level asset license copy contains the same text.
- **MicroDuck:** [LICENSE alongside the hosted robot](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/IsaacLab/Robots/PollenRobotics/MicroDuck/LICENSE).

Python code provenance remains in [PROVENANCE.txt](src/isaaclab_tutorial/tasks/velocity/config/microduck/PROVENANCE.txt).
