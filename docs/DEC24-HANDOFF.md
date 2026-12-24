# Shanghai Bund — Dec 24, 2026 handoff

## Latest playable reconstruction
Version 0.292 is an offline, single integrated preview. Geographic coverage encompasses the full target. The capture interval spans 495.8 m; the curved navigation path is approximately 513.7 m. Day, dusk and night share the same scene. The corridor allows up to 6.4 m lateral movement around the capture path, limited by the estimated boundaries. Photorealism is **not** achieved.

To play, extract both base v0.267 parts into one folder (merge Full-scene), then extract the cumulative v0.292 update into that same folder, overwriting the HTML and manifest. The intermediate v0.281 and v0.288 updates are unnecessary. Open Bund-quality-viewer.html and choose Full-scene from the folder selector. Start walking and use WASD or the arrows; Escape returns to controls. No server or network is required.

Verification: 1,183 referenced assets matched SHA-256 exactly. Twelve actual settled browser checks passed with no network or browser errors, three near tiles loaded at each station, working day/dusk/night, keyboard movement and optional visitors. The separate navigation test sampled 3,000 positions and actual east/west walks at three stations. V0.288 was tested across 72 compass views and 48 lateral translations; v0.292 adds 11 inferred railing/seawall seam segments and passed 52 endpoint comparisons plus the final 12 settled checks. The foliage backing is a voxel-estimated mesh with real, agreeing training-only texture.

## Data and code recovery
The public code repository is https://github.com/SamS581/shanghai-bund. Checkpoint 291 is 2e57652b2d2bd9ff2302892da8df64715c984aa8; the final release checkpoint documents the v0.292 exact hashes. GitHub contains reconstruction scripts, aggregate measurements and selected renderer code; personal source photographs and their calibration remain private. Use the separate recovery index for exact Library asset identifiers.

The v0.267 base plus v0.292 patch recreate the selected playable result. Do not assume the newest experimental source/model from every checkpoint is selected: the release manifest is authoritative. For a new experiment, preserve the selected exact asset hashes, frozen whole-photo training/holdout roles, and camera poses.

## Priority after travel
The main barrier is **input/view coverage and close-range reconstruction**, not route length. The existing many experiments have shown improvements in regional image errors, but close vegetation, people, rails, thin structures, incomplete lower buildings and occluded surfaces are still visibly flawed. Some day and night lighting is approximate rather than independent continuous captures. A render using current scene is not equivalent to a source photograph.

1. Start by inspecting 360-degree novel views and identifying the worst regions in the existing all-angle benchmark. Establish a visible quality gate, not just a lower mean RGB error.
2. Prefer adaptive, full-resolution Gaussian training with multiple lateral baselines and geometry constraints. Existing native and CPU training pipelines and datasets can be reused. Do not simply increase the point count: many prior denser models added halos. Preserve independent entire panorama holdouts and test translated eye-height paths.
3. Treat repeated/insufficiently observed thin geometry (rails, lamp poles), vegetation, and dynamic people separately in layered, metric geometry. Avoid using a photographed pedestrian as a static stretched surface. Expand only supported geometry; identify any inferred surface.
4. Obtain more contiguous low-crowd footage under actual daytime and nighttime illumination, ideally from parallel lanes or viewpoints near rail and planted border. Calibrate lens groups and poses separately. Build lighting-specific appearance on shared static geometry rather than treating a recolor as observed source data.
5. Keep an offline, single-viewer package with exact checksums, actual browser navigation and cache bounds. Accept a new default only after controlled held-out and motion tests show visible benefit. Keep unselected experiments reproducible.
6. CPU work can continue without the laptop GPU: prepare poses, labels, masks, stereo, geometry, textures, recovery and bounded CPU training. High-resolution adaptive optimization will be substantially slower. Do not assume equivalent final quality is possible from the current limited capture; realistic quality may require new capture.

Source provenance: Mapillary andreymaznyak and filipb (CC BY-SA 4.0), OpenStreetMap (ODbL 1.0), and Samuel's personally authorized media. Reconstructed and inferred portions must stay distinguished. Personal-source imagery and EXIF/calibration should not be published without express permission.
