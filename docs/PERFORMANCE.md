# Rendering performance
Use `npm run build` for bundle validation and `node scripts/benchmark.mjs` for deterministic cloud browser frame-cost samples. The benchmark runs Vite locally, opens a fixed 800 × 450 viewport in Chromium with the SwiftShader software GPU, warms one frame, advances three deterministic render steps and calls `gl.finish()`. `QUALITY=low` or `QUALITY=high` restricts the run. `CHROMIUM_PATH` optionally selects a compatible executable already installed on the test machine.

Initial same-machine low-quality check (three synchronized warmed samples, static Pudong-facing camera, no photo projection):

| | v0.7 | v0.8 |
|---|---:|---:|
| Median synchronous step | 63.4 ms | 34.6 ms |
| Min–max | 21.6–66.9 ms | 34.6–39.8 ms |
| Reported final-pass triangles | 168,595 | 162,081 |
| Reported final-pass draw calls | 143 | 157 |

The median fell by ~45% in this short **software-renderer microbenchmark**; this is not representative of a gaming GPU or a guarantee of real-time FPS. The sample size is small, renderer/shader caching and process load matter, and the optimization deliberately reuses a reflection for up to three still-camera frames. Thus compare both moving and still viewpoints on a hardware GPU before claiming 60 FPS.

v0.8:
- Fixed low/high modes; default auto chooses an adaptive display render resolution between 75% and device-capped pixel ratio. Low/high capture modes never adapt.
- Spatially segmented vegetation and other repeated geometry allow Three.js to cull offscreen chunks; extra draw calls are traded for reduced alpha-heavy scene work.
- Low/auto river reflection recalculates at most every four frames while nearly stationary, or immediately when view translation/rotation exceeds thresholds. High mode updates every frame. Water wave sampling frequency is reduced to mitigate distant shimmer.
- Auto shadows use smaller maps and a moving local shadow region. Update shadows at a time or position threshold, rather than rebuilding all shadow maps each render.
- Split optional photograph projection code into a lazily loaded chunk; base scene remains usable without photographic texture downloads.
- Navigation steps at most 50 ms internally and catches up for up to 250 ms frame gaps, so slow machines do not slow player movement as severely.

The low or high quality mode can be selected via `?quality=low` or `?quality=high`; default is auto. `?capture=1` disables automatic animation and reports capture, not FPS.
