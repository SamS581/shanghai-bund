"""Actual candidate from the previous integrated walking position and
reserved calibrated map image. No claims until actual render review."""
import os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=(p/'render_integrated_physical_828.py').read_text()
src=src.replace("qa=p/'integrated-physical-828-actual'","qa=p/'hsbc-native-drum-863-actual'")
src=src.replace("mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);","mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);\n for material in bpy.data.materials:\n  if material.use_nodes:\n   for node in material.node_tree.nodes:\n    if node.type=='VALUE' and node.name=='840 native day fixed facade':node.outputs[0].default_value=1. if mode=='day' else 0.\n ")
exec(compile(src,'841 native walking QA','exec'))
