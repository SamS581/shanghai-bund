# Checkpoint 616 — actual lateral translation and restart-safe scene
A saved composed version of the selected physical scene is now a valid
candidate for efficient repeat rendering. The actual 640px north-east
day RGB framebuffer after reloading was byte-identical to the earlier
fresh-composed raw RGB image. The separately denoised result differs
at a negligible mean of 0.0000000574 normalized RGB. This demonstrates
one same-pose reload, not an assertion that every mode or viewpoint
will always match byte-for-byte.

The original and translated dusk views are from the same route station
244 m at lateral +1.2 m and -2.8 m, respectively, a 4.0 m change.
Foreground furniture and nearby vegetation exhibit actual geometric
parallax while distant landmarks remain coherent. This does not meet
lifelike visual quality: pavement blotches, generic context facades
and insufficient vegetation still read as modeled imagery. Both
positions remain in the previously certified walking envelope.

A directional wave material candidate retains the physical water geometry,
existing color/reflections and IOR; replaces the procedural normal stack
with overlapping hypothesized gravity and capillary waves. Actual
same-pose day/night evaluation is queued, no appearance improvement is
claimed until tested.
