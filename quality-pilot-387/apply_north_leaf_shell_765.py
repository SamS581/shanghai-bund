"""Experimental replacement for the earlier northern photo-shell with
physical individual leaves. Existing botanical branches and outer leaves
stay; only the old reconstructed opacity shell is disabled."""
import bpy
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
s=(p/'apply_central_leaf_shell_753.py').read_text().replace('central-canopy-739','north-canopy-606').replace('753','765')
o=bpy.data.objects.get('590 northern mature foliage opacity core')
if o is not None:o.hide_render=True
print("765 prior optional shell present",o is not None,flush=True)
exec(compile(s,'north_physical_leaf_765','exec'))
