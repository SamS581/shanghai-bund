"""Save current verified architecture candidate with the initial validated
white front; not a final selected scene, day/night tests pending."""
import bpy
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-724-central-facades-WIP.blend'))
