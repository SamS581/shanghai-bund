"""Isolated dusk run for 584, without preceding night mode mutation; same
camera, exposure and render settings as the selected 588 reserved comparison."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
s=(p/'render_north_architecture_581.py').read_text()
s=s.replace("for z,lat in [(-175,1.)]:","for z,lat in []:").replace("for q in cases:\n","for q in cases[1:2]:\n")
exec(compile(s,'north_architecture_isolated_dusk','exec'))
