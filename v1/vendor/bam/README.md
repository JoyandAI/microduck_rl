# Better Actuator Models

OpenMicroDuck V1 uses the [BAM](https://github.com/Rhoban/bam) runtime for [mjlab training](bam/mjlab.py) and [MuJoCo replay](bam/mujoco.py). Both load the [HD-1910 m6 model](bam/params/hd1910/m6.json).

Install from the [V1 project](../../docs/01-linux.md). The actuator registry imports the controller classes for all supported servo families.

[Apache License 2.0](LICENSE)
