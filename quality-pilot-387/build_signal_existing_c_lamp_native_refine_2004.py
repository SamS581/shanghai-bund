"""Re-register the existing C fixture as a physically grounded group using
five native training camera views and three independent reserves. Preserve
existing mesh topology, pier surface materials, and all unrelated objects.
Adjust pole height anchored to actual supported stone footing, not a floating
vertical translation. Dusk-only optional material gradient."""
import bpy,numpy as np,json,hashlib,runpy,sys
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def refine(mode='dusk',gradient=True):
 f=json.loads((R/'old-c-lamp-native-fit-private.json').read_text());q=json.loads((R/'old-c-lamp-native-fit-public.json').read_text());audit=json.loads((R/'old-c-lamp-receiver-audit-private.json').read_text());assert q['reserveMedianNativePx']<6.0 and q['reserveMaximumNativePx']<18.;assert audit['sourceRouteClearanceM']>4
 W=lambda p:np.array([p[0],-p[2],p[1]],np.float64);targetTop=W(f['points']['top']);targetBottom=W(f['points']['bottom'])
 s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();pole=bpy.data.objects['1743 C grounded pole-shade'];pier=bpy.data.objects['1743 C grounded pier']
 def world(o):return np.array([tuple(o.matrix_world@v.co)for v in o.data.vertices],np.float64)
 P,G=world(pole),world(pier)
 shadeMat=next(j for j,m in enumerate(pole.data.materials)if m and 'opal tapered shade'in m.name);vid=set(k for f in pole.data.polygons if f.material_index==shadeMat for k in f.vertices);S=P[list(vid)]
 lo,hi=S.min(0),S.max(0);axis=(lo+hi)/2;delta=targetTop[:2]-axis[:2];assert np.linalg.norm(delta)<1.5
 glo,ghi=G.min(0),G.max(0);gc=(glo+ghi)/2;xy=np.array([gc[:2]+delta,glo[:2]+delta,ghi[:2]+delta,[glo[0]+delta[0],ghi[1]+delta[1]],[ghi[0]+delta[0],glo[1]+delta[1]]]);support=[]
 for pt in xy:
  u=Vector((pt[0],pt[1],ghi[2]+2));deck=None
  for _ in range(35):
   hit,l,n,ix,o,ma=s.ray_cast(deps,u,Vector((0,0,-1)),distance=15)
   if not hit:break
   if n.z>.65 and ('upper path'in o.name.lower() or 'upper deck'in o.name.lower() or 'promenade'in o.name.lower()):deck=float(l.z);break
   u=l+Vector((0,0,-.015))
  assert deck is not None,('no deck receiver',pt.tolist());support.append(deck)
 assert np.ptp(support)<.03
 # Match existing pier bottom to median support; preserve near-identical deck slope.
 floorZ=float(np.median(support));dz=floorZ-glo[2];assert abs(dz)<.10
 oldP0=P[:,2].min();newP0=oldP0+dz;oldShade0,oldShade1=lo[2],hi[2];newShade0,newShade1=targetBottom[2],targetTop[2]
 scaleLow=(newShade0-newP0)/(oldShade0-oldP0);scaleShade=(newShade1-newShade0)/(oldShade1-oldShade0);assert .8<scaleLow<1.2 and .8<scaleShade<1.25
 def zmap(z):
  a=np.asarray(z);return np.where(a<oldShade0,newP0+(a-oldP0)*scaleLow,np.where(a<=oldShade1,newShade0+(a-oldShade0)*scaleShade,a+newShade1-oldShade1))
 P2=P.copy();P2[:,:2]+=delta;P2[:,2]=zmap(P[:,2]);G2=G.copy();G2[:,:2]+=delta;G2[:,2]+=dz
 def setworld(obj,V):
  if obj.data.users>1:obj.data=obj.data.copy()
  inv=obj.matrix_world.inverted()
  L=np.asarray([tuple(inv@Vector(v))for v in V],np.float32);obj.data.vertices.foreach_set('co',L.ravel());obj.data.update()
 setworld(pier,G2);setworld(pole,P2)
 moved=[]
 for o in s.objects:
  if o.type=='LIGHT'and '1743 inferred C ' in o.name:
   v=np.array(o.matrix_world.translation);v[:2]+=delta;v[2]=zmap(v[2]);mat=o.matrix_world.copy();mat.translation=Vector(v);o.matrix_world=mat;moved.append(o.name)
 bpy.context.view_layer.update()
 if gradient:
  assert mode=='dusk'
  mod=runpy.run_path(str(Path.cwd()/'quality-pilot-387/refine_signal_existing_measured_shade_colors_2004.py'));mod['apply_shades'](gradient=True)
 # World coordinate hash after actual Blender mesh update.
 def meshhash(o):
  V=world(o).astype('<f4');F=np.asarray([j for p in o.data.polygons for j in p.vertices],dtype='<i4')
  return hashlib.sha256(V.tobytes()+F.tobytes()).hexdigest()
 after=world(pole)[list(vid)];alo,ahi=after.min(0),after.max(0);assert abs(alo[2]-newShade0)<.0002 and abs(ahi[2]-newShade1)<.0002
 return {'mode':mode,'horizontalTranslationM':float(np.linalg.norm(delta)),'pierVerticalAdjustmentM':dz,'receiverSupportRays':len(support),'receiverSupportRangeM':float(np.ptp(support)),'routeCenterlineClearanceM':audit['sourceRouteClearanceM'],'poleHeightScale':float(scaleLow),'shadeHeightScale':float(scaleShade),'diffuserHeightM':float(ahi[2]-alo[2]),'poleGeometrySHA256':meshhash(pole),'pierGeometrySHA256':meshhash(pier),'lightsMoved':len(moved),'duskGradientApplied':gradient,'limits':'Reversible group re-registration with source-supported diffuser and actual receiver. Physical pier/pole shape approximate; actual independent rendered views and walking-height coherence required before selection. Light energy not measured.'}
if __name__=='__main__':
 mode=sys.argv[sys.argv.index('--mode')+1] if '--mode'in sys.argv else 'dusk'
 report=refine(mode=mode,gradient=mode=='dusk');print(json.dumps(report),flush=True);(R/f'old-c-lamp-native-refine-{mode}-public.json').write_text(json.dumps(report,indent=2))
 if '--save-as' in sys.argv:
  out=Path(sys.argv[sys.argv.index('--save-as')+1]);bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=False)
