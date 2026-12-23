# Surface-sample fusion experiment, December 23
Purpose: test whether replacing partially overlapping calibrated video meshes with a single compact oriented-surface-disc renderer improves free-view imagery. This is not trained Gaussian splatting.

Three variants were tried:
- Raw two-pixel source stride: 159,463 samples from sixteen calibrated views, 109,734 fused discs, 20,165 samples with other-view depth agreement, 45 rejected conflicting samples. Large foreground discs and unstable normals produced distracting streaks.
- Higher-density raw filtering: full source pixels, local depth/normal consistency, 5.5 cm voxel fusion, smaller discs and a near-camera corridor filter. 407,394 samples, 257,025 retained discs; 55,606 other-view agreement checks and 118 rejected conflicting samples. The output looked less noisy but entirely missed substantial walls.
- Fused regularized grids: existing plane-regularized calibrated surface grids, corresponding sampled photographic color and local normals. 228,743 samples, 155,969 retained discs; 32,232 voxels contained multiple samples (not a holdout accuracy metric). Some façade features were recognizable but large occlusion holes and near-view streaks remained.

All variants were rendered in an offline WebGL experiment at original and translated camera positions. They did not meet the project's visual standard and the experimental renderer/assets have intentionally not been added to the default scene or build. The reproducible refined raw and regularized fusion preprocessors are available under scripts/experiment_raw_surfels.py and scripts/experiment_regularized_surfels.py. The inputs are the previously documented LOVE SHANGHAI CC BY 4.0 video reconstructions and map registration; no new imagery is bundled.

Conclusion: simple disc fusion is insufficient with the present sparse, noisy source coverage. Reliable contiguous multi-view capture, strong surface constraints and either learned radiance-field optimization or carefully verified textured mesh data remain necessary. Prioritize higher-quality coverage and stable surface replacement.
