"""Apply the independently tested central physical foliage sampling method
to the previously supported northern canopy texture. Preserve the original
strict 606 mask, no new unsupported leaf locations."""
from pathlib import Path
p=Path('quality-pilot-387')
s=(p/'prepare_central_leaf_shell_753.py').read_text().replace('central-canopy-739','north-canopy-606').replace('central-canopy-738','north-canopy-589').replace('canopy-native-radiance-no-grid-746.png','canopy-native-radiance-atlas.png').replace('753','765')
# 606 has strict source-conditioned opacity gating; retain this mask.
exec(compile(s,'north_leaf_sampling_765','exec'))
