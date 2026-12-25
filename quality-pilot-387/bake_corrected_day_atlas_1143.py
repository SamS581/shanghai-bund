"""Bake only actual public day source consensus onto fixed metric 3D faces.
New 1140 cameras + 1141 depth/identity/alpha; no old pose constants or
dusk-to-day invented windows. Choose native-supported rectified resolution,
require at least two source views and both capture stations at each retained
texel. Unsupported facade is transparent; no generated inpainting.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
p=Path('quality-pilot-387');s=p/'north-context-1016';d=s/'joint-bank-1091';src=s/'active-day-1104/corrected-day-1141';out=d/'corrected-day-atlas-1143';out.mkdir(exist_ok=True)
G=json.load(open(s/'actual-north-context-1029-private.json'));C=json.load(open(d/'geometry-1091-private.json'));I=json.load(open(d/'actual-pass-indices-1100-private.json'));R=json.load(open(src/'report-1141-public.json'));M=json.load(open(src/'manifest-1141-private.json'))
eligible={q['objectId']:q for q in R['palette'] if q['sourceGroups']>=2 and q['sampleCount']>=40};V=[]
for k,q in enumerate(M):
 a=np.asarray(Image.open(src/f'north-day-{k}-1141-rgba-private.png').convert('RGBA'),dtype='f4')/255;H,W=a.shape[:2];dep=np.asarray(Image.open(src/f'north-day-{k}-1141-depth.png').convert('RGB'),dtype='i4');idx=np.asarray(Image.open(src/f'north-day-{k}-1141-id.png').convert('RGB'),dtype='i4')
 V.append({'k':k,'group':k//3,'C':np.array(q['cameraWorldM']),'R':np.array(q['rotationWorldToCamera']),'K':np.array(q['intrinsicsNormalized'])*[W,H,W,H],'rgb':a[...,:3],'alpha':a[...,3],'depth':(dep[...,0]*256+dep[...,1])*3500/65535,'id':idx[...,0]*256+idx[...,1],'W':W,'H':H})
rows=[];thumbs=[]
def uv(P,q):
 r=(P-q['C'])@q['R'].T;z=r[...,2];fx,fy,cx,cy=q['K'];u=r[...,0]/np.maximum(z,1e-6)*fx+cx;v=r[...,1]/np.maximum(z,1e-6)*fy+cy;return u,v,z,r
for i in sorted(eligible):
 o=C.get(str(i),G[i]);pts=np.asarray(o['V'],'f8');center=pts.mean(0);ID=I[o['object']]
 for fi,face in enumerate(o['F']):
  if len(face)!=4:continue
  a=pts[face];h=np.ptp(a[:,1]);order=np.argsort(a[:,1]);low=a[order[:2]];high=a[order[2:]];L=np.linalg.norm(low[1]-low[0])
  if h<5 or L<1.1:continue
  if np.linalg.norm(high[0,[0,2]]-low[0,[0,2]])>np.linalg.norm(high[1,[0,2]]-low[0,[0,2]]):high=high[::-1]
  if max(np.linalg.norm(high[0,[0,2]]-low[0,[0,2]]),np.linalg.norm(high[1,[0,2]]-low[1,[0,2]]))>.8:continue
  N=np.cross(low[1]-low[0],high[0]-low[0]);N/=max(np.linalg.norm(N),1e-8)
  if np.dot(a.mean(0)-center,N)<0:N=-N
  corners=np.array([low[0],low[1],high[1],high[0]]);sizes=[]
  for q in V:
   if np.dot(q['C']-a.mean(0),N)/np.linalg.norm(q['C']-a.mean(0))<.25:continue
   u,v,z,_=uv(corners,q)
   if z.min()<=100:continue
   pix=np.stack([u,v],-1);sizes.append([max(np.linalg.norm(pix[1]-pix[0]),np.linalg.norm(pix[2]-pix[3])),max(np.linalg.norm(pix[3]-pix[0]),np.linalg.norm(pix[2]-pix[1]))])
  if not sizes:continue
  real=np.max(sizes,axis=0);Wt=int(np.clip(np.ceil(real[0]),6,160));Ht=int(np.clip(np.ceil(real[1]),8,256));u,v=np.meshgrid((np.arange(Wt)+.5)/Wt,(np.arange(Ht)+.5)/Ht);pos=(1-v[...,None])*(low[0]+u[...,None]*(low[1]-low[0]))+v[...,None]*(high[0]+u[...,None]*(high[1]-high[0]));A=[];Ms=[];Wg=[]
  for q in V:
   u2,v2,z,r=uv(pos,q);x=np.clip(np.floor(u2).astype('i4'),0,q['W']-1);y=np.clip(np.floor(v2).astype('i4'),0,q['H']-1);inside=(z>100)&(u2>=.5)&(u2<q['W']-.5)&(v2>=.5)&(v2<q['H']-.5);dist=np.linalg.norm(r,axis=-1);facing=np.sum((q['C']-pos)*N,axis=-1)/np.maximum(dist,.001)
   vis=inside&(facing>.22)&(q['id'][y,x]==ID)&(abs(q['depth'][y,x]-dist)<np.maximum(3.5,.009*dist))
   # Nearest measured color sample for source-edge safety, no blending across
   # transparent/mismatched geometry pixels. Cross-station blend only.
   weight=np.where(vis&(q['alpha'][y,x]>.55),q['alpha'][y,x]*facing/np.maximum(dist/600,.1)**1.4,0)
   A.append(q['rgb'][y,x]);Ms.append(weight>0);Wg.append(weight)
  A=np.stack(A);Ms=np.stack(Ms);Wg=np.stack(Wg);groups=Ms[:3].any(0)&Ms[3:].any(0);good=groups&(Ms.sum(0)>=2);ws=Wg.sum(0);rgb=(A*Wg[...,None]).sum(0)/np.maximum(ws[...,None],1e-9)
  e=(abs(A-rgb[None])*Ms[...,None]).sum((0,3))/np.maximum(Ms.sum(0)*3,1);good&=e<.09;n=int(good.sum())
  if n<max(20,int(Wt*Ht*.065)):continue
  # No extrapolated or repeated motif; proven actual color opaque, edge
  # falloff by support count. Unobserved material fully transparent.
  alpha=np.where(good,np.where(Ms.sum(0)>=3,.96,.75),0);rgb=np.where(good[...,None],rgb,0);rgba=np.dstack([rgb,alpha]);name=f'{i:03d}-face-{fi}-1143-rgba-private.png';Image.fromarray(np.uint8(np.clip(rgba[::-1]*255+.5,0,255))).save(out/name)
  rec={'object':o['object'],'objectId':i,'face':fi,'vertexIndices':[int(z) for z in face],'cornersWorld':corners.tolist(),'sizeM':[float(L),float(h)],'shape':[Ht,Wt],'maxProjectedSourceExtentPx':real.tolist(),'observedTexels':n,'unobservedTexels':int(Wt*Ht-n),'observedFraction':float(n/(Wt*Ht)),'meanObservedRGBMAE':float(e[good].mean()),'texture':name};rows.append(rec);thumbs.append((rec,np.uint8(rgba[::-1]*255)))
 print(i,o['object'],len([q for q in rows if q['objectId']==i]),flush=True)
assert rows,'no qualified faces'
summary={'faces':rows,'qualifiedFaces':len(rows),'qualifiedObjects':len(set(q['objectId'] for q in rows)),'observedSourceTexels':sum(q['observedTexels'] for q in rows),'unobservedTexels':sum(q['unobservedTexels'] for q in rows),'inferredTextureTexels':0,'limits':'Actual corrected public source colors mapped to fixed 3D quad at source projected extent. At least one source each station, modeled nearest depth and identity match and low RGB disagreement. No inpainting, no inferred windows or heldout colors, no claim of physically calibrated albedo. Actual render required.'};(out/'report-1143-private.json').write_text(json.dumps(summary,indent=2));(out/'report-1143-public.json').write_text(json.dumps({k:v for k,v in summary.items() if k!='faces'},indent=2));print({k:v for k,v in summary.items() if k!='faces'},flush=True)
W=640;h=180;proof=Image.new('RGB',(W,max(1,(len(thumbs)+3)//4)*h),'#222');dr=ImageDraw.Draw(proof)
for j,(q,a) in enumerate(thumbs):
 im=Image.fromarray(a,'RGBA');im.thumbnail((150,150));x=j%4*160;y=j//4*h;proof.paste(im,(x,y),im);dr.text((x+2,y+153),f"{q['objectId']}:{q['face']} {q['observedFraction']:.0%}",fill='white')
proof.save(out/'proof-1143-private.jpg',quality=94)
