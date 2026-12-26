"""Conservative temporary render-only frustum pruning across a planned camera set.
Retains all direct-view AABBs and an angular margin, never saves or overwrites
source scene. Unseen indirect illumination/reflections can change. Not a
navigation asset policy or photometric benchmark."""
import bpy,numpy as np,math,gc
from mathutils import Vector,Matrix

def prune_for_camera_set(scene,camera_rows,margin_deg=23.,near_keep_m=12.):
    """camera_rows are (location_world, orientation_quaternion, half_horizontal_rad, half_vertical_rad)."""
    fr=[]
    for location,quat,hf,vf in camera_rows:
        inv=(Matrix.Translation(Vector(location))@quat.to_matrix().to_4x4()).inverted()
        # Clip expansion before a 90deg plane degeneracy.
        fr.append((inv,math.tan(min(math.radians(87),hf+math.radians(margin_deg))),math.tan(min(math.radians(87),vf+math.radians(margin_deg)))))
    parents={o.parent.name for o in scene.objects if o.parent is not None};removed=[];hidden=[]
    for ob in list(scene.objects):
        if ob.type!='MESH' or ob.name in parents or len(ob.constraints) or len(ob.modifiers):continue
        if ob.hide_render:hidden.append(ob.name);continue
        corners=[ob.matrix_world@Vector(x) for x in ob.bound_box];outside_all=True
        for inv,tx,ty in fr:
            bc=np.array([tuple(inv@x)for x in corners]);z=-bc[:,2]
            outside=any((np.all(z<-.5),np.all(bc[:,0]>z*tx+.5),np.all(bc[:,0]<-z*tx-.5),np.all(bc[:,1]>z*ty+.5),np.all(bc[:,1]<-z*ty-.5)))
            lo=bc.min(0);hi=bc.max(0);nearest=np.maximum(np.maximum(lo,-hi),0.)
            if not outside or np.linalg.norm(nearest)<=near_keep_m:outside_all=False;break
        if outside_all:removed.append(ob.name)
    print('preview direct-frustum union',len(camera_rows),'hidden',len(hidden),'outside all',len(removed),flush=True)
    obs=[bpy.data.objects.get(n)for n in removed+hidden];bpy.data.batch_remove(ids=[x for x in obs if x is not None]);
    for group in (bpy.data.meshes,bpy.data.materials,bpy.data.images):
        ids=[x for x in group if x.users==0 and getattr(x,'type',None)!='RENDER_RESULT'];bpy.data.batch_remove(ids=ids)
    gc.collect();bpy.context.view_layer.update()
    return {'cameraCount':len(fr),'marginDeg':margin_deg,'nearKeepM':near_keep_m,'hiddenMeshCount':len(hidden),'outsideAllCount':len(removed),'hiddenNames':hidden,'outsideAllNames':removed,'limits':'Ephemeral render-only conservative direct geometry retention. Indirect light/reflections may differ; not a matched photometric benchmark, not a navigable scene asset.'}
