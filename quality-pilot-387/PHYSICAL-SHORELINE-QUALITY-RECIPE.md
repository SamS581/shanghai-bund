# Physical shoreline quality workflow (work in progress)

The 490 m west-bank target remains the priority. A previous browser walkthrough exists, but these newer physical-scene Cycles render checkpoints are not yet a replacement playable build or a claim of lifelike fidelity. Source photographs, calibrated poses, texture derivatives, prepared `.blend` scene bases and recovery archives are kept separately in the user's private storage. This repository intentionally contains scripts, attribution and aggregate validation instead of redistributing private photo derivatives. Restore the verified private project data and base scene before running the examples below.

## Verified physical options

- Six derived regional decks cover the target park/promenade; actual walking-height checks use 1.65 m above verified physical paving. Source-informed textures and measured/approximate building fixtures are distinct.
- Dusk: local independently validated first-region Pudong grid (CP1264), northern forward/Pudong and rectangular façade (CP1247/1249/1257), source-direction sky and first-region reflection scope (CP1265). The sky scopes and selective rectangular plane do not establish continuous region-to-region visual quality. Middle route skyline gaps and distorted existing layers remain. CP1269 middle-route experiment improves source-building color error across three independent poses but produces visibly disconnected far-bank fragments; **not selected**. Optional `BUND_MIDDLE_PUDONG=1` is an experimental diagnostic only, with activation limited to the fitted training path. A separate continuous-depth far-bank ribbon and region-specific analytical dusk sky are prepared but not yet actual-render validated. CP1270 adds four robust middle-region physical facade-plane candidates and a stricter continuous low-bank support ribbon; both are source-only preparation, not selected scene changes. See CP1269/CP1270 for exact next independent actual tests.
- Day: optional clear-day appearance with source-time astronomical direction and representative clear-sky color, CP1261. Keep prior overcast variant available. A clear-day water material trial (CP1268) improves representative tone at one matched north-region actual view, but is optional until wider validation. Do not copy dusk photographic radiance into daylight surfaces; alternative grid rejected (CP1252).
- Night: retain night-specific landmark imagery and use locally validated northern illumination correction. CP1266 optional early-path haze/fill variant has two matched actual comparisons, and the full night route scan preview has three real views. Wider-area photometry remains inferred and needs verification.
- Optional static visitor poses: HSRD-100 by Digital Reality Lab, CC BY 4.0, attribution in `HSRD100-VISITOR-ATTRIBUTION.md`; 22 scanned poses and linked mesh instances. Full six-region preview population validated at CP1262, no claim of animated crowd or actual presence of these subjects in Shanghai. Do not remove attribution from deliverable.

## Physical render examples

Cached dusk scene (source static cache must already exist):

```bash
BUND_REGION_CULL=1 BUND_REGION_LOCAL_SKY=1 BUND_FIRST_PUDONG=1 \
BUND_ANALYTIC_SKY=1 BUND_LOCAL_WATER=1 BUND_FORWARD_PROXY=complete-canopy \
BUND_ENDPOINT_CONTEXT=1 BUND_ENDPOINT_CROWD=1 BUND_FORWARD_SKYLINE=1 \
BUND_PUDONG_SKYLINE=1 BUND_FORWARD_SKY_CLEANUP=1 BUND_TOWER_RECTANGULAR=1 \
BUND_SCAN_CROWD=1 BUND_SCAN_EXTENDED=1 BUND_SCAN_FULL_ROUTE=1 BUND_CROWD_WIDTH=510 \
BUND_NO_LIGHT_TREE=1 BUND_VENDOR_DETAIL=1 BUND_HEDGE_BAND=1 \
blender -b <private-integrated-static-cache.blend> -t 2 -P quality-pilot-387/render_signal_original_corridor_cached_walk_2004.py -- 265 first:80:east sixth:140:north
```

This selects source-region options separately in the physical renderer; it is not a seamless playback/streaming guarantee. The optional `BUND_QUALITY=1` preview uses up to 64 samples, adaptive threshold 0.045 and 2048 texture limit; the raw output remains unfiltered. For a separate, clearly identified visual copy use the verified Intel OIDN color-only tool; never substitute for raw holdout evaluation. This is a render-quality test, not reconstruction or interactive performance improvement.

For daytime or night use the selected private lighting-mode `.blend`, `render_signal_original_corridor_six_2004.py -- day|night tour ...`. For clear day include `clear-day clear-day-v2`; for night use `night-fill-balanced night-fill-local night-heritage-balanced`; optionally test `night-early-haze-fill` with the private training color JSON. `scan-crowd scan-extended scan-full-route endpoint-crowd` use the optional licensed source-scan population. All combined configurations need actual test coverage; preserve prior verified builds and assets when an experiment regresses.

## Remaining quality gates

1. Source-matched building and skyline reconstruction in all route regions, especially middle stretches and occlusions. Avoid global use of locally validated image-depth overlays. Complete geographic continuity without visible pop or holes.
2. Close physical fixtures, foliage and realistic material detail in all viewing directions, not only matched source viewpoints. Improve source-constrained vegetation and river appearance, while preserving accurate walkable geometry.
3. Independent night appearance and illumination across the route, plus stable animated crowd locomotion and believable interactions; existing source-scanned poses are static.
4. Optimize higher-quality physical scene into a coherent interactive runtime, test full actual walking, smooth region transitions, memory/frame rates on target hardware, and delivery/offline behavior. Do not call this finished until scene-wide day and night quality meets the user's visual standard.

## Provenance and recovery

Keep private source derivatives, calibration, source-photo selections, render outputs, and scene checkpoints in the owner's private backup, not public GitHub. Public repository contains reproducible code and aggregate audit findings. Resume from the last verified main commit (not an interrupted candidate). A preparation archive is not an integrated or tested build. The earlier web walkthrough remains a separate baseline; these newer high-quality physical scene renders are not an interactive release.
