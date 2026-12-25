"""Recover the physically missing stone rail base and native observed bin.
Manifest prior measured/profile data used directly; generic repeated curb
outside measured intervals and two duplicate bins remain approximate."""
import bpy,math,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
exec(compile((p/'enhance_scene.py').read_text().replace("ROOT/'bund-progress'","ROOT/'bund-repo'").split('# 1. Replace the placeholders')[0],'shared_physical_geometry','exec'))
r=M['railDetail'];curb=source_mat('physical rail native granite curb',AS/r['stoneCurbFile'],rough=.76);nt=curb.node_tree;tex=next(n for n in nt.nodes if n.type=='TEX_IMAGE');tex.extension='REPEAT'
P=[];F=[];UV=[]
for z in np.linspace(-201,294,991):
 x=edge(z);y=gy(x,z);w=float(r['curbWidthM']);h=float(r['curbHeightM'])
 cross=[(x-w*.85,y-.02),(x-w*.85,y+h-.018),(x+w*.15,y+h-.018),(x+w*.15,y-.05)]
 for j,(a,b) in enumerate(cross):P.append((a,b,z));UV.append((z/.98,[0,h,h+w,2*h+w][j]/.98))
 if len(P)>4:
  k=len(P)-8
  for j in range(3):F.append((k+j,k+4+j,k+5+j,k+j+1))
o=mesh('continuous photo-guided stone river rail curb',P,F,curb,UV);o.data.update()
# Local exact front of the measured bin, with estimated side/back and curved lid.
bins=[r['bin']]+[b for seg in r.get('segments',[]) for b in seg.get('bins',[])]
front=source_mat('native actual refuse bin front',AS/r['bin']['frontFile'],rough=.69);body=mat('bin dark charcoal side',(.04,.044,.040),.72,.12);lid=mat('bin black powder coated lid',(.025,.028,.027),.64,.18)
rows=[]
for b in bins:
 x,z=b['frontCenterXZ'];th=float(b['angleRad']);w=float(b['widthM']);h=float(b['frontHeightM']);dep=float(b['depthM']);base=float(b['baseY']);rise=float(b['lidRiseM']);n=np.array([math.cos(th),0,-math.sin(th)]);t=np.array([math.sin(th),0,math.cos(th)]);c=np.array([x,base,z]);center=c+n*dep*.5
 box('photo-guided refuse bin solid backing',(center[0],base+h*.5,center[2]),(dep,h,w),body,th,.03)
 a=c-t*w*.5-n*.013;bb=c+t*w*.5-n*.013
 quad('native observed refuse bin front',[a,bb,bb+[0,h,0],a+[0,h,0]],front)
 box('photo-guided dark bin lid',(center[0],base+h+rise*.38,center[2]),(dep+.025,rise*.72,w+.035),lid,th,.035)
 rows.append({'id':b['id'],'measured':b['id']=='A-bin','widthM':w,'depthM':dep})
report={'curbLengthM':495,'curbWidthM':r['curbWidthM'],'curbHeightM':r['curbHeightM'],'recoveredBins':rows,'limits':'Prior manifest curb profile and stone photograph; extrapolated outside the measured rail sections. Bin A front independently measured, unobserved volume inferred. Other two appearances approximate. No claim of additional survey measurements.'};(p/'rail-curb-451-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-451-fixture-candidate.blend'))
