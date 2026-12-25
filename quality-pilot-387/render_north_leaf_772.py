"""Matched northwest whole-photo candidate replacing the prior photo-shell
with 765 physical leaves. Same camera and smooth sky as 768, for isolation."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';s=(p/'render_smooth_sky_768.py').read_text().replace("qa=p/'route-sky-768-actual'","qa=p/'north-leaf-772-actual'").replace("for variant in ['baseline','smooth766']:","for variant in ['leaf765']:").replace("variant=='smooth766'","variant=='leaf765'")
exec(compile(s,'north_leaf_772','exec'))
