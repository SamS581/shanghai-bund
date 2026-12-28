# Checkpoint 986: local night promenade light balance

The previous model's inferred near-promenade area light was too bright and uniformly lit the walking surface. Reduced only that light from 550 W to 120 W, preserving the existing sky, geometry, materials and all other lights. The identical-camera actual Blender renders from three walking-height positions show roughly half the previous encoded pavement luminance; no daytime or dusk changes. A 60 W experiment was not selected because it further darkened the already-underlit lower plaza.

Six nearby actual 2025 night photographs (Mapillary, CC BY-SA 4.0) show much darker pavement with distinct localized pools and long shadows, but they are not same-camera or calibrated photometric references. These are visual diagnostics, not exact measured lighting or a photorealism claim. A future pass should reconstruct actual nearby lamp geometry and improve the underlit street and lower plaza using source-informed localized illumination rather than uniformly lifting exposure.

Source images, markings, renders and model deltas remain in the authorized private project continuation archive. Public files contain only reproducible code and aggregate measurements. The geometry and two other lighting modes remain unchanged from CP985.
