"""Actual active physical scene first-hit geometry audit from translated
walking-eye positions. Approximate direct UV texture meters per texel,
projected image pixel footprint at 1536px horizontal. Source projection,
procedural/tiled mixes, transparency and ray-cast instance visibility
explicitly separated; not a photorealism score, no new render or edits.
Helps identify visibly texture-limited nearby world surfaces rather than
assuming every blur is low preview resolution.
"""
import bpy,json,numpy as np,math,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';o=p/'active-texel-density-1471';o.mkdir(exist_ok=True);E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];S=bpy.context.scene
def gy(x,z):
 a,b,c=G['planeYXZ'];Y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);Y=Y*(1-t)+(a*x+b*z+c)*t
 return float(Y)
def classify(name,mat):
 s=(name+' '+mat).lower()
 if any(k in s for k in ('hsrd','crowd cc0','anonymous visitor','rocketbox','scanned visitor')):return 'synthetic visitor'
 if any(k in s for k in ('water','huangpu','river surface')):return 'river'
 if any(k in s for k in ('foliage','leaf','leaves','tree','hedge','shrub','bark','branches','canopy')):return 'foliage'
 if any(k in s for k in ('paving','pavement','promenade','walkway','granite floor','road surface')):return 'ground'
 if any(k in s for k in ('rail','lamp','bench','pier','seat','fence','vendor','sign','guard','bollard','directory','curb','wall ledge')):return 'near fixture'
 if any(k in s for k in ('building','facade','tower','hotel','customs','bank','skyline','city','bund','roof')):return 'architecture'
 if any(k in s for k in ('boat','barge','ship','ferry','vessel')):return 'boat'
 return 'other'
def image_info(ma):
 if not ma or not ma.use_nodes:return [],[]
 direct=[];other=[]
 for n in ma.node_tree.nodes:
  if n.type!='TEX_IMAGE' or n.image is None or min(n.image.size)<2:continue
  size=tuple(int(v)for v in n.image.size);inp=n.inputs.get('Vector')
  # Only direct UV coordinates, no hidden Mapping/Math scaling. Image
  # with no vector input uses active UV in mesh surface shaders.
  if inp and not inp.is_linked:direct.append((size,None))
  elif inp and inp.is_linked:
   node=inp.links[0].from_node;soc=inp.links[0].from_socket
   if node.type=='UVMAP':direct.append((size,node.uv_map or None))
   elif node.type=='TEX_COORD' and soc.name=='UV':direct.append((size,None))
   else:other.append(size)
 return direct,other
matcache={};facecache={}
def polygon_m_per_texel(me,fi,world,ma):
 # Use exact hit matrix for evaluated instance face. Cache by mesh,
 # face index and scale, since rotation does not change metric area.
 if fi<0 or fi>=len(me.polygons):return None
 mkey=ma.name if ma else '';
 if mkey not in matcache:matcache[mkey]=image_info(ma)
 direct,other=matcache[mkey]
 if not direct:return None
 poly=me.polygons[fi];scale=tuple(round(float(v),4)for v in world.to_scale());key=(me.name,fi,scale,mkey)
 if key in facecache:return facecache[key]
 # Use projected world polygon area with fan triangles (valid convex
 # triangles/quads; triangulated scene meshes dominate).
 verts=np.array([world@me.vertices[i].co for i in poly.vertices]);area=.5*sum(np.linalg.norm(np.cross(verts[i]-verts[0],verts[i+1]-verts[0]))for i in range(1,len(verts)-1))
 result=[]
 for size,uvname in direct:
  uv=me.uv_layers.get(uvname)if uvname else me.uv_layers.active
  if not uv:continue
  a=np.asarray([uv.data[i].uv for i in poly.loop_indices]);uarea=.5*abs(float(np.sum(a[:,0]*np.roll(a[:,1],-1)-a[:,1]*np.roll(a[:,0],-1))))
  if area>1e-8 and uarea>1e-9:result.append(math.sqrt(area/(uarea*size[0]*size[1])))
 # Best possible direct image density, not necessarily active blend.
 q=min(result)if result else None;facecache[key]=q;return q
prev=bpy.app.driver_namespace['apply_selected_923'];prev('dusk');bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();W,H=1536,1024;fov=78;fx=W/(2*math.tan(math.radians(fov)/2));xs=np.linspace(-.93,.93,36);ys=np.linspace(-.92,.92,24);summary=[];globalStats={};sampleCount=0
def hit(P,V):
 rem=1800.
 for k in range(8):
  ok,loc,n,i,ob,mt=S.ray_cast(dg,P,V,distance=rem)
  if not ok:return None
  original=getattr(ob,'original',ob);name=original.name.lower()
  if getattr(original,'hide_render',False) or name.startswith(('crowd cc0','scanned visitor','hsrd visitor')):
   dd=(loc-P).length+.025;P=loc+V*.025;rem-=dd;continue
  return loc,n,i,ob,mt
 return None
# Eight positions, eight headings sample the complete continuous path.
for z in np.linspace(E[0,0]+3,E[-1,0]-3,9):
 x=float(np.interp(z,E[:,0],E[:,1]));C=Vector((x,-float(z),gy(x,z)+1.65))
 for az in np.arange(8)*np.pi/4:
  forward=Vector((math.cos(az),math.sin(az),0));right=Vector((-math.sin(az),math.cos(az),0));up=Vector((0,0,1));counts={}
  for yy in ys:
   for xx in xs:
    V=(forward+right*(xx*W/2/fx)+up*(yy*H/2/fx)).normalized();q=hit(C,V);sampleCount+=1
    if q is None:
     counts['sky'] = counts.get('sky',0)+1;continue
    loc,n,fi,ob,mt=q;mat=None
    if ob.type=='MESH' and fi>=0 and fi<len(ob.data.polygons):
     k=ob.data.polygons[fi].material_index
     if k<len(ob.material_slots):mat=ob.material_slots[k].material
    cat=classify(ob.name,mat.name if mat else '');counts[cat]=counts.get(cat,0)+1
    r=globalStats.setdefault(cat,{'hits':0,'directUVTextureHits':0,'otherMappedTextureHits':0,'proceduralOrNoImageHits':0,'density':[],'distance':[],'texelsPerPhysicalScreenPixel':[],'potentialLimited':0})
    r['hits']+=1;dist=float((loc-C).length);r['distance'].append(dist);mk=mat.name if mat else '';
    if mk not in matcache:matcache[mk]=image_info(mat)
    direct,other=matcache[mk];pitch=polygon_m_per_texel(ob.data,fi,mt,mat)if ob.type=='MESH'else None
    if pitch is not None:
     r['directUVTextureHits']+=1;screen=dist/fx/max(abs(V.dot(n)),.15);ratio=screen/max(pitch,1e-8);r['density'].append(pitch);r['texelsPerPhysicalScreenPixel'].append(ratio);r['potentialLimited']+=int(ratio<1.)
    elif other or direct:r['otherMappedTextureHits']+=1
    else:r['proceduralOrNoImageHits']+=1
  summary.append({'stationM':float(z),'headingDeg':float(az*180/np.pi),'rayCount':len(xs)*len(ys),'surfaceClassCounts':counts})
 print('1471 audited walking station',z,flush=True)
result={}
for k,r in globalStats.items():
 result[k]={a:b for a,b in r.items()if a not in ('density','distance','texelsPerPhysicalScreenPixel')};result[k].update({'medianDistanceM':float(np.median(r['distance'])),'medianDirectTexelPitchM':float(np.median(r['density']))if r['density']else None,'medianDirectTexelsPerScreenPixel':float(np.median(r['texelsPerPhysicalScreenPixel']))if r['texelsPerPhysicalScreenPixel']else None,'directTexturePotentialLimitedFraction':r['potentialLimited']/max(r['directUVTextureHits'],1)})
rep={'actualSceneMode':'dusk','requestedHorizontalResolutionPx':W,'walkingPositionCount':9,'headingCountPerPosition':8,'totalRaySamples':sampleCount,'categories':result,'viewRows':summary,'limits':'First-hit BVH of actual physical scene, approximate hidden/instance/transparent handling; ray samples at eye positions. Direct UV estimated best source texture density only, not active mix or image correctness. Projection/other mappings unknown, not scored. No image quality or realtime performance claim.'};(o/'audit-1471-public.json').write_text(json.dumps(rep,indent=2));print('1471 actual scene audit',result,flush=True)
