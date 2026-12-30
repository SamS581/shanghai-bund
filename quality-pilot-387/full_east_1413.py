"""Compose a new private CP959 Blender copy with a checked promenade start."""
from pathlib import Path
import runpy
import sys
import bpy


def stage(name):
    return runpy.run_path(str(Path(__file__).with_name(name+'.py')))


def settings(scene):
    r=scene.render
    c=scene.camera
    return (c.name,c.data.lens,tuple(c.location),tuple(c.rotation_euler),
            r.engine,r.resolution_x,r.resolution_y,r.resolution_percentage,
            scene.cycles.samples,scene.world.name)


if __name__=='__main__':
    frame,out=[Path(p).resolve() for p in sys.argv[sys.argv.index('--')+1:]]
    if out.exists() or out.suffix!='.blend' or not frame.is_file():
        raise ValueError('Supply a source frame and an unused private .blend path')
    s=bpy.context.scene
    original=settings(s)
    print('original settings',original,'objects',len(s.objects),flush=True)
    driver=stage('walk_eye_1401')
    driver['apply_skyline'](frame)
    stage('rail_detail_1403')['apply'](s)
    stage('river_slope_1404')['apply'](s)
    for name in ('aurora_1406','east_corner_1407','south_bank_1408',
                 'podium_1409','bank_grove_1410','bank_edge_1412'):
        stage(name)['apply'](frame)
    bpy.context.view_layer.update()
    assert settings(s)==original
    image=bpy.data.images.load(str(frame),check_existing=True)
    if not image.packed_file:
        image.pack()
    eyes=driver['stations'](s)
    assert image.packed_file and len(eyes)==49
    conflicts=stage('clearance_1405')['check'](s,eyes)
    if conflicts:
        raise ValueError(f'Blocked shoreline: {conflicts}')
    # Preserve the old west-facing object, including its animation.
    from mathutils import Vector
    camera=bpy.data.cameras.new('Promenade lens')
    camera.lens=24
    camera.clip_end=5000
    start=bpy.data.objects.new('Promenade start',camera)
    s.collection.objects.link(start)
    start.location=eyes[0]
    start.rotation_euler=Vector((1,.215,.055)).to_track_quat('-Z','Y').to_euler()
    s.camera=start
    s.render.resolution_x=864
    s.render.resolution_y=512
    print('Original camera retained',original[0],'new start',start.location,flush=True)
    s['east_study_revision']=1413
    print('composed',len(s.objects),flush=True)
    result=bpy.ops.wm.save_as_mainfile(filepath=str(out),copy=True,compress=True)
    assert 'FINISHED' in result
