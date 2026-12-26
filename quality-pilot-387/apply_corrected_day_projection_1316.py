"""Mode-safe update of exact public DAY source graph using 1141 full native
camera maps at 1140 fixture-recalibrated poses. Preserve all old nodes and
image bindings in dusk/night (and existing 1109 shared geometry callback).
Source RGB unchanged, visibility/model consistency and conservative alpha
recomputed. Fixed 3D projection, never viewer-facing.
"""
import bpy,json,numpy as np,re,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=p/'north-context-1016/active-day-1104';d=src/'corrected-day-1141'
G=bpy.data.node_groups['403 exact source visibility north-day-472'];graph=json.load(open(src/'indexed-graph-1104-private.json'))['nodes'];manifest=json.load(open(d/'manifest-1141-private.json'));poses=json.load(open(p/'day-train-pose-1140/source-poses-1140-private.json'));camRows=[];tex=[];oldmode=bpy.app.driver_namespace['apply_selected_923']
for j,q in enumerate(graph):
 name=q.get('image','');m=re.fullmatch(r'north-day-(\d+)(?:-(depth|id))?\.png',name)
 if not m:continue
 k=int(m[1]);typ=m[2] or 'rgba-private';n=G.nodes[q['name']];assert n.type=='TEX_IMAGE' and n.image and n.image.name==name,(name,n.name,n.image.name)
 im=bpy.data.images.load(str(d/f'north-day-{k}-1141-{typ}.png'),check_existing=True)
 if m[2]:im.colorspace_settings.name='Non-Color'
 tex.append((n,n.image,im))
 if m[2]:continue
 fix=poses[str(k)];C=np.array(fix['C']);R=np.array(fix['R']);V=[C[[0,2,1]]*[1,-1,1],*(R[:,[0,2,1]]*[1,-1,1])]
 for i,(z,v) in enumerate(zip((13,12,11,10),V)):
  gn=graph[j-z];a=G.nodes[gn['name']];assert a.type=='VECT_MATH' and a.operation==('SUBTRACT' if i==0 else 'DOT_PRODUCT')
  sock=a.inputs[1];old=np.array(sock.default_value);assert np.max(np.abs(old-np.array(gn['inputs'][1]['default'])))<1e-5
  camRows.append((sock,tuple(old),tuple(float(w) for w in v)))
 # The exact normalized focal/principal-point values remain unchanged.
 K=np.array([graph[j-t]['inputs'][1]['default'] for t in (7,4,6,3)])
 assert np.max(abs(K-np.array(fix['Knormalized'])))<1e-7
assert len(tex)==18 and len(camRows)==24,(len(tex),len(camRows))
def mode(mode):
 oldmode(mode)
 switch=mode=='day' and os.getenv('BUND_DAY_NORTH_CLEAN','0')=='1'
 for q,old,new in camRows:q.default_value=new if switch else old
 if switch:
  for n,old,new in tex:n.image=new
 else:
  for n,old,new in tex:n.image=old
bpy.app.driver_namespace['apply_selected_923']=mode
report={'sourceCameraConstants':len(camRows),'sourceImages':len(tex),'nativeDimensions':list(tex[0][2].size),'mode':'day-only corrected source projection; 1109 shared physical geometry','limits':'Corrected 1140 camera positions and full recomputed native model visibility. Same source images and conservative source alpha. Prior camera constants and texture bindings restored outside day. Actual independent registered reserve and translated walking eye tests required.'}
(d/'scene-1316-projection-public.json').write_text(json.dumps(report,indent=2));print('1316 source graph',report,flush=True)
