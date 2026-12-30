"""Private CP1423. Save a timed, level camera move along the 49 pavement hits."""
from pathlib import Path
import runpy
import sys
import bpy
from mathutils import Vector

def apply(scene):
    d=runpy.run_path(str(Path(__file__).with_name('walk_eye_1401.py')))
    eyes=d['stations'](scene)
    camera=scene.camera
    assert len(eyes)==49 and not camera.animation_data
    scene.render.fps=24
    scene.render.fps_base=1.
    scene.frame_start=1
    scene.frame_end=241
    for i,eye in enumerate(eyes):
        camera.location=eye
        camera.keyframe_insert(data_path='location',frame=1+i*5)
    for curve in camera.animation_data.action.fcurves:
        for key in curve.keyframe_points:
            key.interpolation='LINEAR'
    camera.animation_data.action.name='Promenade • 12.714 m east view'
    for i,name in ((1,'Quay'),(121,'Open span'),(241,'Lamp pier')):
        scene.timeline_markers.new(name,frame=i)
    scene.frame_set(1)
    # The sun-facing return on the SWFC aperture was clipping to white.
    # Limit direct highlights on the narrow inner faces while preserving
    # the main facade and the geometry of the opening.
    obj=scene.objects['measured upperLandmarks']
    m=obj.data
    slot=m.materials.find('SWFC blue silver glass')
    assert slot>=0
    inner=m.materials[slot].copy()
    inner.name='SWFC recessed mullions'
    shader=inner.node_tree.nodes['Principled BSDF']
    shader.inputs['Metallic'].default_value=.06
    shader.inputs['Roughness'].default_value=.65
    shader.inputs['Specular IOR Level'].default_value=.04
    m.materials.append(inner)
    view=Vector((1,-.083,0)).normalized()
    normal=obj.matrix_world.to_3x3().inverted().transposed()
    count=0
    for f in m.polygons:
        if f.material_index!=slot or (obj.matrix_world@f.center).z<430:
            continue
        if abs((normal@f.normal).normalized().dot(view))<.58:
            f.material_index=len(m.materials)-1
            count+=1
    assert count>0
    print('recess faces',count,flush=True)
    m.update()
    scene['east_study_revision']=1424


if __name__=='__main__':
    out=Path(sys.argv[sys.argv.index('--')+1]).resolve()
    if out.exists() or out.suffix!='.blend':
        raise ValueError('Specify a new private .blend path')
    apply(bpy.context.scene)
    assert 'FINISHED' in bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True)
