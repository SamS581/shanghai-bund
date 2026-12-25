"""Same previously frozen independent northwest photo used in 790.
New 810 physically carved foliage candidate only. No reference used by renderer."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';s=(p/'render_north_leaf_790.py').read_text().replace('north-leaf-790-actual','north-leaf-811-actual').replace('leaf789','leaf810')
exec(compile(s,'north_leaf_811','exec'))
