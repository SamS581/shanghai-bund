"""Private CP1414. Anchor observed glass to the Shanghai Tower shell."""
from pathlib import Path
import runpy
import numpy as np


def assign(obj,mask,uvs,mat):
    mesh=obj.data
    layer=mesh.uv_layers.get('IFC Surface') or mesh.uv_layers.new(name='IFC Surface')
    mesh.materials.append(mat)
    index=len(mesh.materials)-1
    ids=np.empty(len(mesh.loops),dtype=np.int32)
    mesh.loops.foreach_get('vertex_index',ids)
    starts=np.empty(len(mesh.polygons),dtype=np.int32)
    mesh.polygons.foreach_get('loop_start',starts)
    selected=mask[ids]
    assert np.all(np.logical_and.reduceat(selected,starts)==np.logical_or.reduceat(selected,starts))
    faces=np.empty(len(starts),dtype=np.int32)
    mesh.polygons.foreach_get('material_index',faces)
    faces[selected[starts]]=index
    mesh.polygons.foreach_set('material_index',faces)
    coords=np.empty((len(ids),2),dtype=np.float32)
    layer.data.foreach_get('uv',coords.ravel())
    coords[selected]=uvs[ids[selected]]
    layer.data.foreach_set('uv',coords.ravel())
    mesh.update()
    print('mapped',mat.name,selected[starts].sum(),flush=True)


def points(obj):
    m=np.asarray(obj.matrix_world)
    return np.array([v.co[:] for v in obj.data.vertices])@m[:3,:3].T+m[:3,3]


def apply(scene):
    pearl=runpy.run_path(str(Path(__file__).with_name('pearl_1415.py')))
    mat=pearl['photo'](scene)
    mat.name='Shanghai Tower daylight observation'
    gain=next(n for n in mat.node_tree.nodes if n.type=='VECT_MATH')
    gain.inputs[1].default_value=(1.34,1.08,.94)
    obj=scene.objects['measured upperLandmarks']
    obj.data=obj.data.copy()
    x,y,z=points(obj).T
    mask=y<-390
    assert mask.sum()==66570
    # Use local angular bounds of the twisting floorplate at each height.
    bearing=-(y+208)/(x-52.4)
    h=[310,350,400,450,500,550,600,640]
    a=np.interp(z,h,[.14616,.14796,.15035,.15306,.15582,.15705,.15656,.15649])
    b=np.interp(z,h,[.20256,.20303,.20308,.20289,.20203,.20095,.19930,.1981])
    t=np.clip((bearing-a)/(b-a),0,1)
    rows=[100,180,300,465,670,895]
    v=100+(639.62-z)*2.41
    left=np.interp(v,rows,[514,516,523,535,547,545])
    right=np.interp(v,rows,[624,634,650,676,701,721])
    u=left+t*(right-left)
    v+=11*(1-t)**3
    assign(obj,mask,np.column_stack(((3150+u)/5712,1-(1200+v)/4284)),mat)
