"""Reapply CP1400 to the lower sector and check physical eye placement."""
from pathlib import Path
import runpy
import sys
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def apply_skyline(frame):
    root = Path(__file__).parent
    def stage(name):
        return runpy.run_path(str(root/(name+'.py')))
    stage('ifc_shell_1390')['apply'](str(frame))
    stage('pudong_entry_1391')['correct']()
    stage('east_glass_1392')['apply'](str(frame))
    stage('glass_roof_1393')['apply']()
    stage('river_hotel_1394')['apply'](str(frame))
    stage('curved_glass_1395')['apply'](str(frame))
    stage('context_glass_1396')['apply']()
    stage('boc_tower_1397')['apply'](str(frame))
    stage('bocom_pair_1398')['apply']()
    stage('pingan_1399')['apply'](str(frame))
    stage('context_extend_1400')['apply']()


def prepare(frame):
    view=runpy.run_path(str(Path(__file__).with_name('ifc_view_1389.py')))
    scene=view['view']()
    apply_skyline(frame)
    scene.camera.data.lens = 24
    scene.camera.rotation_euler = Vector((1,.215,.055)).to_track_quat('-Z','Y').to_euler()
    scene.render.resolution_x = 864
    scene.render.resolution_y = 512
    scene.render.use_persistent_data = True
    return scene


def stations(scene):
    o = scene.objects['photographic paving band tile-10']
    mesh = o.data
    pavement = BVHTree.FromPolygons([o.matrix_world@v.co for v in mesh.vertices],
                                    [p.vertices[:] for p in mesh.polygons])
    eyes = []
    for i in range(49):
        d = i*.25
        point = Vector((52.4-.35*d,-208+d,2))
        hit = pavement.ray_cast(point,Vector((0,0,-1)),6)[0]
        if hit is None:
            raise ValueError(f'No pavement under station {i}')
        eyes.append(hit+Vector((0,0,1.65)))
    print('Eye endpoints',eyes[0],eyes[-1], 'length',sum((a-b).length for a,b in zip(eyes,eyes[1:])),flush=True)
    return eyes


def render(scene,eye,path):
    assert not path.exists()
    scene.camera.location = eye
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


if __name__ == '__main__':
    frame,dest = [Path(p).resolve() for p in sys.argv[sys.argv.index('--')+1:]]
    dest.mkdir(exist_ok=False)
    s = prepare(frame)
    track = stations(s)
    for i in (0,48):
        render(s,track[i],dest/f'eye{i}.png')
