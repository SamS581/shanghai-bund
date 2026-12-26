# Checkpoint 714 — actual local physical granite selection candidate

The original calibrated 1400 isolated swatches predicted the actual scene's
local display color much better than the prior pale uncalibrated material.
The 1395 test now includes all four actual calibrated frames and denoised
outputs (two frozen whole-photo native daytime crops, two translated
walking-eye views). Across the two camera crops, fixed whole-ground RGB
MAE decreased **16.87% and 22.08%** against the old physical surface;
grain RMS deviation decreased **28.48% and 28.32%**. Dark stripe masks
improved ~81% and 80% in RGB, while light stone remains a little too dark
(and light-only error worsens). Native narrow joints are clearer, their
exact spatial phase remains approximate, and close texture/scene realism
is still below the final standard. Prepare a mode-safe local selection
hook for a new composition; do not alter the frozen route-wide trial.

To address illumination variation directly, prepare five source TRAIN
camera crops (three fit, two reserved), geometry-fixed material-interior
masks and actual on-scene fitting code. It fits only the light material,
keeps the calibrated dark stone fixed, then evaluates on unused TRAIN
cameras before touching the whole-photo appearance benchmark.
The actual fit is pending.

Two additional broad near-field reconstruction experiments fail:
native joint x/elevation rail line fit tested 1,236 stations and 143
offsets with 108 fit/36 separate geometry-reserve cameras. 165 stations
had fit evidence, only 44 candidate stations had enough reserve
visibility, no continuous interval qualified. A strict low garden
masonry depth fit recovered 8,421 samples; broad static-semantics trial
68,688, but neither passed the frozen multi-camera contiguous geometry
gate. No unsupported rail or stone walls are inserted. Preserve the
earlier active fixtures and central seat.

Four full-route appearance reserve and four walking-height day/dusk/night
tests as well as independently measured foliage infill remain in the
actual render queue. No claim of lifelike or final playable completion.
Source photos, exact calibration data, renders and derivative assets
are private, and not included in this code/aggregate checkpoint.
