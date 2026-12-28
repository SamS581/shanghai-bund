"""Apply independently accepted physical tower and upper stone in one
loaded scene process; avoid intermediate gigabyte scene files. Original
mode visitor scene remains unchanged until actual output validated."""
import runpy,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';os.environ['BUND_DEFER_SAVE']='1';runpy.run_path(str(p/'build_signal_missing_landward_tower_2004.py'),run_name='__main__');os.environ.pop('BUND_DEFER_SAVE',None);runpy.run_path(str(p/'build_signal_measured_upper_extension_detail_2004.py'),run_name='__main__')
