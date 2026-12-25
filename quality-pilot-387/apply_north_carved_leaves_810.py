"""Render 810 carved and thinned curved leaf surfaces in place of the
three optional trial layers. Original base botanical trees are unmodified.
"""
import bpy
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
src=(p/'apply_central_leaf_shell_753.py').read_text().replace('central-canopy-739','north-canopy-606').replace('753','810')
exec(compile(src,'north_carved_leaf_810','exec'))
