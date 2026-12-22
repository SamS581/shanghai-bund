# Shanghai Bund — walkable digital twin

## Objective
A photorealistic, first-person browser experience along an initial 300–500 m section of the Bund, with recognizable historic facades and geographically accurate views across the Huangpu River to Pudong.

## Engineering approach (provisional)
Use a local metric coordinate frame anchored to surveyed geographic coordinates. Evaluate licensed captured geometry and Gaussian splats before committing to a hybrid mesh/splat renderer. Use explicit collision geometry, physically based water, atmospheric perspective, and progressive spatial streaming. Start with a desktop browser and one fixed daylight condition.

## Research gates
- Identify legally redistributable Shanghai imagery, geometry and elevation data; record source, license, attribution and coverage before importing any asset.
- Compare captured splats, textured photogrammetry and authored PBR meshes against matched reference viewpoints.
- Verify shoreline geometry, promenade elevation, building positions and skyline angular alignment.
- Evaluate browser memory, GPU frame time, load time and visual artifacts on representative hardware.

## Acceptance criteria
- Continuous walkable shoreline with eye-height camera, collision boundaries and mouse-look.
- Recognizable historic buildings and Pudong landmarks, correctly placed and scaled.
- Convincing water, reflections, shadows, materials and atmosphere.
- Target 60 FPS on capable desktop hardware; report measured hardware and settings rather than claiming unmeasured performance.
- No unlicensed assets or undisclosed placeholder geometry in a release presented as photorealistic.

## Status
Project initialized. No reconstruction assets acquired, renderer implemented or visual benchmarks performed yet. Asset availability and licensing are the primary feasibility gates.
