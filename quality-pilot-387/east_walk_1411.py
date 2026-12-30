"""Private CP1401 Blender sector. Args: frame, new directory, samples, mode."""
import runpy
import sys
from pathlib import Path
from mathutils import Vector

def stage(name):
    return runpy.run_path(str(Path(__file__).with_name(name+'.py')))


if __name__=='__main__':
    source,directory,n,mode=sys.argv[sys.argv.index('--')+1:]
    assert mode in ('before','after','walk')
    frame=Path(source).resolve()
    dest=Path(directory).resolve()
    dest.mkdir(exist_ok=False)
    driver=stage('walk_eye_1401')
    s=driver['prepare'](frame)
    eyes=driver['stations'](s)
    stage('rail_detail_1403')['apply'](s)
    stage('river_slope_1404')['apply'](s)
    if mode!='before':
        for name in ('aurora_1406','east_corner_1407','south_bank_1408',
                     'podium_1409','bank_grove_1410','bank_edge_1412'):
            stage(name)['apply'](frame)
    if mode!='walk':
        s.camera.data.lens=57
        s.camera.rotation_euler=Vector((1,-.175,.092)).to_track_quat('-Z','Y').to_euler()
    s.cycles.samples=int(n)
    for i in ((0,48) if mode=='walk' else (0,)):
        driver['render'](s,eyes[i],dest/f'eye{i}.png')
