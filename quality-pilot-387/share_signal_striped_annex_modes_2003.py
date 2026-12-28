"""Reproduce identical selected source-constrained geometry and planar UV
in another lighting mode, retain that mode's actual existing materials
before the bounded photo-albedo overlay. Do not save large intermediate."""
import os,runpy,sys
assert sys.argv[-1] in ('day','night');os.environ['BUND_NO_GEOMETRY_INTERMEDIATE']='1'
runpy.run_path('quality-pilot-387/build_signal_striped_annex_geometry_2003.py',run_name='__main__')
runpy.run_path('quality-pilot-387/build_signal_striped_annex_native_texture_2003.py',run_name='__main__')
