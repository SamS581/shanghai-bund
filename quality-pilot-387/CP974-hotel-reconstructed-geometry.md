# Checkpoint 974 — connected hotel shaft, cornice and roof correction

The former tiny façade atlases were rebaked against corrected physical geometry, not merely sharpened. Four visible vertical shaft edges were constrained using eight independent training panoramas. The projecting cornice and roof eaves were separately triangulated, and the connected physical mesh and its three existing wall plates were transformed together. Rear shape and in-between story geometry remain inferred. The three wholly held-out rows 64, 66 and 85 were not used for geometry or color fitting.

* Shaft-edge median error on reserve 85: 63.44 → 4.17 native pixels; reserves 64 and 66: 7.93 → 4.45 and 7.00 → 5.40 pixels.
* Roof held-out corner median on reserve 85: 30.61 → 9.20 pixels. Height knots above the same fixed base changed from 60.69/64.81/73.44 m to 59.09/62.07/70.84 m.
* Native source-baked wall plates and three partially supported crown faces are packed in the selected Blender scene. Rendered whole-crop RGB error falls 3.5% and 10.1% in two reserves; the third rises 2.7%. Mean error decreases 5.1%. The corrected close silhouette is a visible improvement; substantial foliage occlusion and inaccurate roof openings remain.
* Reopening validates four connected meshes and all three packed crown faces. The actual walking-height render was generated as well. No claim of lifelike completion or a survey-grade structure is made.

The prior CP973 geometry is recoverable; selected scene exact SHA-256 0896e97ccb60f5edde66640d34432c086aad316919758f8f836337656650e28e (954446204 bytes). Delta replay was verified byte-for-byte. Source photographs, derived render proofs and exact private training annotations are retained in the owner's private project storage rather than committed.
