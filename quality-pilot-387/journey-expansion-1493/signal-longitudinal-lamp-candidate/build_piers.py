"""Bounded visual candidate C/D lanterns using measured shade geometry and source-constrained pier.
All mesh output local XYZ meters, no navigation or scene changes.
"""
from pathlib import Path
import numpy as np,json
from PIL import Image
D=Path(__file__).resolve().parent;J=D.parent;L=J/'signal-night-near-lantern-candidate-1708';R=json.load(open(D/'longitudinal-lantern-candidates-public.json'))['candidates'];Q=json.load(open(D/'pier-final-parameters-private.json'))
A=json.load(open(L/'lantern-candidates-public.json'))['landmarks']['A'];template=np.load(L/'near-lantern-A-measured-axis.npz')
materials=json.load(open(L/'materials-public.json'))['materials']
# Static front stone samples, cropped only where no visitors; apparent source exposure, not albedo.
patches={'C':{62:[352,306,363,318],63:[353,307,362,322]},'D':{62:[341,322,357,350],65:[350,315,356,328]}}
stone={}
for k,vs in patches.items():
 pix=[]
 for i,(x0,y0,x1,y1)in vs.items():
  a=np.asarray(Image.open(D/f'pier-native-{k}-{i}-private.jpg').convert('RGB'))[y0:y1+1,x0:x1+1].reshape(-1,3)
  s=a.max(1).astype(float)-a.min(1);m=(s<55)&(a.mean(1)>50)&(a.mean(1)<180);pix.extend(a[m].tolist())
 stone[k]={'sampleCount':len(pix),'medianSRGB':np.median(pix,axis=0).tolist()if pix else None}
materials += [{'id':6,'name':'gray-green weathered stone pier body','baseColor':[.27,.30,.27],'roughness':.82,'metallic':0},
{'id':7,'name':'lighter smooth stone coping','baseColor':[.34,.35,.32],'roughness':.70,'metallic':0},
{'id':8,'name':'dark stone plinth / shadow joint','baseColor':[.19,.21,.19],'roughness':.86,'metallic':0}]
axis={'C':np.array(R['C']['axisXZ']),'D':np.array([207.2721322,514.86933781])}
shade={'C':[R['C']['capTopY'],R['C']['lowerRimY'],R['C']['visibleWidthMedianM']], 'D':[1.26321518,.70867808,R['D']['visibleWidthMedianM']]}
path=np.load(J/'signal-upper-path-geometry-1725/upper-path-triangles.npz');T=path['V'][path['F']]
def ground(x,z):
 a=T[:,0][:,[0,2]];b=T[:,1][:,[0,2]]-a;c=T[:,2][:,[0,2]]-a;k=np.array([x,z])-a;det=b[:,0]*c[:,1]-b[:,1]*c[:,0];ii=np.abs(det)>1e-12
 B=np.full(len(T),np.nan);G=B.copy();B[ii]=(k[ii,0]*c[ii,1]-k[ii,1]*c[ii,0])/det[ii];G[ii]=(b[ii,0]*k[ii,1]-b[ii,1]*k[ii,0])/det[ii];i=np.flatnonzero((B>=-1e-8)&(G>=-1e-8)&(B+G<=1+1e-8))
 if not len(i):return None
 p=T[i,0,1]+B[i]*(T[i,1,1]-T[i,0,1])+G[i]*(T[i,2,1]-T[i,0,1]);j=np.argmax(p);return float(p[j])
def unit(a):return a/np.linalg.norm(a)
a=unit(np.array([.5424,.8401]));n=np.array([-a[1],a[0]])
def save(name,V,F,M,UV=None):
 V=np.asarray(V,np.float32);F=np.asarray(F,np.int32);M=np.asarray(M,np.int16);f=V[F];area=np.linalg.norm(np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]),axis=1)/2
 if UV is None:UV=np.stack([f[:,:,0]+f[:,:,2],f[:,:,1]],-1)
 np.savez_compressed(D/name,V=V,F=F,M=M,UV=UV)
 return {'vertices':len(V),'triangles':len(F),'degenerateBelow1e-9M2':int((area<1e-9).sum()),'boundsXYZ':[V.min(0).tolist(),V.max(0).tolist()],'materials':np.unique(M).tolist()}
out={}
for k in ['C','D']:
 along,across,length,width,top,th,_=Q[k]['parameters'];cen=axis[k]+a*along+n*across
 # footprint full support: test 9×5 samples, including overhanging cap corners for safety.
 checks=[]
 for s in np.linspace(-length/2-.025,length/2+.025,9):
  for t in np.linspace(-width/2-.025,width/2+.025,5):
   xz=cen+a*s+n*t;checks.append(ground(*xz))
 assert all(v is not None for v in checks),'unsupported footprint'
 base=min(checks)-.025
 V=[];F=[];M=[]
 def block(L,W,y0,y1,mat):
  rings=[]
  for y in [y0,y1]:
   for sx,sy in [(-1,-1),(1,-1),(1,1),(-1,1)]:
    p=cen+a*L*sx/2+n*W*sy/2;rings.append([p[0],y,p[1]])
  v=np.asarray(rings);f=np.array([(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)])
  cv=v-v.mean(0);vol=np.sum(np.einsum('ij,ij->i',cv[f[:,0]],np.cross(cv[f[:,1]],cv[f[:,2]])))/6
  if vol<0:f=f[:,[0,2,1]]
  off=len(V);V.extend(v);F.extend(f+off);M.extend([mat]*len(f))
 # Actual main face with thin darker ground plinth, top coping slightly overhung. Closed parts overlap by 1mm only.
 block(length+.02,width+.02,base,base+.075,8)
 block(length,width,base+.073,top-th+.001,6)
 block(length+.05,width+.05,top-th,top,7)
 pier=save(f'additional-lantern-{k}-pier-unselected.npz',V,F,M)
 # Template A lamp machining profile; piecewise vertical scale to measured cap/rim.
 v=template['V'].astype(float);f=template['F'];m=template['M'];src=np.array(A['footXYZ']);oldFoot=src[1];oldRim=A['glassY'][0];oldCap=v[:,1].max();newCap,newRim,newWidth=shade[k]
 sc=(newWidth/A['visibleHeadWidthMedianTrainM'])
 # Keep shaft and mounting plate dimensions, taper shade width progressively only above neck.
 yy=v[:,1].copy();w=np.clip((yy-(oldRim-.25))/.26,0,1);radial=1+w*(sc-1)
 v[:,0]=(v[:,0]-src[0])*radial+axis[k][0];v[:,2]=(v[:,2]-src[2])*radial+axis[k][1]
 # Turn square plate only to align with actual coping rectangle; cylindrical shaft unchanged.
 pi=np.unique(f[m==5]);rel=template['V'][pi][:,[0,2]].astype(float)-src[[0,2]]
 v[pi][:,[0,2]]=axis[k]+rel[:,0,None]*a+rel[:,1,None]*n
 v[pi,0]=axis[k][0]+rel[:,0]*a[0]+rel[:,1]*n[0];v[pi,2]=axis[k][1]+rel[:,0]*a[1]+rel[:,1]*n[1]
 v[:,1]=np.where(yy<oldFoot,top+(yy-oldFoot),np.where(yy<=oldRim,top+(yy-oldFoot)*(newRim-top)/(oldRim-oldFoot),newRim+(yy-oldRim)*(newCap-newRim)/(oldCap-oldRim)))
 lamp=save(f'additional-lantern-{k}-pole-shade-unselected.npz',v,f,m,template['UV'])
 # Foot plate vertices must lie in actual cap XZ, with adequate margins.
 fv=v[np.unique(f[m==5])][:,[0,2]];st=(fv-cen)@a;tt=(fv-cen)@n
 footprint=[(cen+s*a*(length+.05)/2+t*n*(width+.05)/2).tolist()for s,t in [(-1,-1),(1,-1),(1,1),(-1,1)]]
 out[k]={'axisXZ':axis[k].tolist(),'capTopY':newCap,'lowerRimY':newRim,'lensWidthM':newWidth,'pierTopY':top,'pierBodyBottomY':base,'pierHeightM':top-base,'pierLengthM':length,'pierWidthM':width,'capThicknessM':th,'footprintCapXZ':footprint,'pathSupportSamples':len(checks),'groundYRangeM':[min(checks),max(checks)],'plateInsideCoping':bool((abs(st)<=(length+.05)/2+1e-6).all() and (abs(tt)<=(width+.05)/2+1e-6).all()),'trainPierMedianPx':float(np.median(Q[k]['trainErrorsPx'])),'trainPierMaxPx':max(Q[k]['trainErrorsPx']),'reservePierMedianPx':float(np.median(Q[k]['reserveErrorsPx'])),'reservePierMaxPx':max(Q[k]['reserveErrorsPx']),'pierReserveIDs':Q[k]['reserve'],'pierMesh':pier,'poleShadeMesh':lamp,'stoneColorEvidence':stone[k],'lightTrialXYZ':[float(axis[k][0]),float((newRim+newCap)/2),float(axis[k][1])],'nightLightTrialBlenderW':230,'nightLightNote':'230 Blender W is prior selected visual-render parameter, not photometric measurement or actual wattage. Use same warm opal material and prior visual radius, only trial if local rail/ground remains coherent.','railOverlapNote':'Actual photos show guardrail ends joining the stone pier cap/body; current selected old rail mesh was not exported for collision check. Do not remove rail beyond exact candidate footprint; integrator must test actual geometry and scoped intersections. No new navigation/access claim.'}
rep={'description':'Source-constrained bounded related C/D pier and lamp physical candidates; no scene or navigation change. C retained older robust shade axis, D adjusted from closer native observations. Pier faces only partly observed; thickness, hidden edges, plinth detail use A/B construction prior.','materials':materials,'candidates':out,'sourceObservations':'fit_piers.py; native 62–70 crops private; C pier train62/63/65 reserve64; D train62–66 reserve67; original longitudinal shade and new direct shade screen separately documented.','limits':'The model retains actual shadowed visual stone color and measured front/cap anchors, but shade profile and unseen pier details are inferred. Ground is exact selected CP864 representation, not a survey. Pole cap transforms are bounded; D close-view training improved substantially with slight heldout degradation, require actual render. No unsupported floating lights.'}
(D/'additional-lantern-physical-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(out,indent=2))
