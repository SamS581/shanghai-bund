# CP1422 — Full daylight scene

From the repository root with the private packed CP1414 file run:

    blender -b --disable-autoexec "$CP1414" --python-exit-code 1 -P quality-pilot-387/skyline_1422.py -- day "$NEW_PRIVATE_BLEND"

Use dusk in place of day to leave the CP1414 sky and sun in place.
The camera faces east from the checked promenade at 26 mm. The combined
daylight file reopened with 15,850 objects and 462 image datablocks.
Verified the 1000×600 start at 20 samples. The original ferry is visible
on the left. The granite top shows bright samples and one inner SWFC jamb
reflects the sky very strongly. The daylight changes are scoped to this
view. The western city still contains baked dusk lighting.
