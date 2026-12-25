# Checkpoint 660 — actual northern urban night haze

The first 1135 station now has all three actual OIDN physical renders.
Adding the 1137 northern sky estimate to the 1134 tower lighting lifts
upper-sky median RGB from [0.035, 0.035, 0.047] to [0.110, 0.129, 0.153].
This yields visible plausible urban haze and a blue-gray water reflection
rather than an excessively black background. The tower remains similarly
illuminated (envelope mean luminance 0.225 vs 0.227; gold pixels 164 vs 163).
Source appearance and exposure differ, so these are descriptive framebuffer
measurements, not a matched nighttime accuracy claim. The remaining nearby
generic dark silhouettes are conspicuous. The second independent translated
station at z=55 m is rendering now.
