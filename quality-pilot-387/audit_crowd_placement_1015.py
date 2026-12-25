"""Inspect actual evaluated instances of optional crowd and their collection
visibility, without rendering or editing. Distinguish hidden/offscreen from
a weak density hypothesis."""
import bpy,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
hook=bpy.app.driver_namespace['apply_selected_923'];hook('dusk');bpy.context.view_layer.update()
Q=json.load(open(p/'route-crowd-990/crowd-holdouts-993-private.json'));rows=[];counts={}
for o in bpy.data.objects:
 if not o.name.startswith('991 anonymous'):continue
 row={'object':o.name,'hideRender':o.hide_render,'hideViewport':o.hide_viewport,'visibleGet':o.visible_get(),'usersCollections':[{'name':c.name,'hideRender':c.hide_render,'hideViewport':c.hide_viewport} for c in o.users_collection],'instanceSource':o.instance_collection.name if o.instance_collection else None,'coordinate':[o.location.x,o.location.z,-o.location.y]}
 rows.append(row)
for i in bpy.context.evaluated_depsgraph_get().object_instances:
 if not i.is_instance or not i.parent:continue
 name=i.parent.original.name
 if name.startswith(('991 anonymous','scanned visitor','crowd CC0','HSRD visitor')):counts[name]=counts.get(name,0)+1
s=bpy.context.scene;allcoll=[]
def traverse(c,path=()):
 x=path+(c.name,);allcoll.append({'path':x,'hideRender':c.hide_render,'hideViewport':c.hide_viewport})
 for ch in c.children:traverse(ch,x)
traverse(s.collection)
visibleProjections=[]
for q in Q:
 C=np.array(q['cameraWorldM']);R=np.array(q['R']);W,H=q['resolution'];F=W/(2*np.tan(np.deg2rad(q['fovDeg']/2)));p0=np.array([r['coordinate'] for r in rows]);p0[:,1]+=1.0;v=(p0-C)@R.T;uv=v[:,:2]/np.maximum(v[:,2,None],.01)*F+[W/2,H/2];ok=(v[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=0)&(uv[:,1]<H)
 visibleProjections.append({'case':q['key'],'inFrameCenters':int(ok.sum()),'inFrameAndEvaluated':int(sum(bool(b) and rows[i]['object'] in counts for i,b in enumerate(ok)))})
report={'optionalObjects':len(rows),'evaluatedOptionalParents':sum(k.startswith('991 anonymous') for k in counts),'evaluatedExistingParents':sum(not k.startswith('991 anonymous') for k in counts),'inFrameProjections':visibleProjections,'uniqueCollectionPaths':[x for x in allcoll if x['path'][-1] in {c['name'] for r in rows for c in r['usersCollections']}],'limits':'Evaluated instance and approximate in-frame center audit, no pixel occlusion claim.'}
(p/'route-crowd-990/placement-1015-private.json').write_text(json.dumps({'report':report,'rows':rows,'evaluatedParents':counts},indent=2));(p/'route-crowd-990/placement-1015-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
