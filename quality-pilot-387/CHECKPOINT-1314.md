# CP1314 — packed pilot east quay A/B

Run from repo root with the private Dec 24 packed pilot. Remove the middle -P east_bank_pilot.py step for the baseline.

    q=quality-pilot-387
    blender -b --disable-autoexec "$PACKED" --python-exit-code 1 -P "$q/east_bank_view.py" -P "$q/east_bank_pilot.py" -P "$q/east_bank_render.py" -- /tmp/quay.png

Actual Cycles 840×480 16-sample renders, same camera and eastern objects enabled. New closed mesh (1928 vertices, 1922 faces, manifold edges and positive volume) follows 241 map stations. Includes a wet toe below and above the existing −5.55 m pilot river, projecting coping and simplified inland fill at the modeled building bases. Dimensions and materials are inferred. © OpenStreetMap contributors, ODbL, https://www.openstreetmap.org/copyright.

A thin continuous shore now supports the isolated leftmost building. The finite northern cutoff is visible. The old radiance mesh still masks much of the new quay and has a detached vertical fragment left of the Pearl. Experimental only. No later-cache or source-image acceptance, no change to defaults. Keep actuals private.
