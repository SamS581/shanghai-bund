"""Compose from CP1414 (full or CP1401 eastern sector)."""
from pathlib import Path
import runpy
import sys
import bpy
from mathutils import Vector


def stage(name):
    return runpy.run_path(str(Path(__file__).with_name(name+'.py')))


def compose(s,day):
    for name in ('pearl_1415','luminaries_1416','crown_1417','north_bank_1418',
                 'museum_1420','harbour_1421'):
        stage(name)['apply'](s)
    if day:
        stage('harbour_1421')['balance'](s)
        stage('daylight_1419')['apply'](s)
    s.camera.rotation_euler=Vector((1,.192,.101)).to_track_quat('-Z','Y').to_euler()
    s.camera.data.lens=26
    s.camera.data.clip_end=5000
    s.render.resolution_percentage=100
    s.render.resolution_x=1000
    s.render.resolution_y=600
    s.cycles.samples=32
    s.cycles.use_denoising=False
    s.cycles.sample_clamp_indirect=2
    s.cycles.sample_clamp_direct=8
    s.render.image_settings.file_format='PNG'
    s['east_study_revision']=1422


if __name__=='__main__':
    mode,path=sys.argv[sys.argv.index('--')+1:]
    out=Path(path).resolve()
    if mode not in ('day','dusk') or out.exists() or out.suffix!='.blend':
        raise ValueError('Specify day or dusk and a new private .blend path')
    compose(bpy.context.scene,mode=='day')
    assert all(i.packed_file for i in bpy.data.images if i.source=='FILE')
    result=bpy.ops.wm.save_as_mainfile(filepath=str(out),copy=True,compress=True)
    assert 'FINISHED' in result
