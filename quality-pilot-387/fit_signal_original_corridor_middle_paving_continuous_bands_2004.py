"""Extract physically coherent dark stone bands from a training-only native atlas.
The atlas is never displayed in the actual experience; this fits world-space
non-emissive material boundaries and aggregate contrast from confirmed texels.
"""
import numpy as np,json
from pathlib import Path
from scipy.ndimage import percentile_filter
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=np.load(R/'original-corridor-middle-paving-continuous-source-grid-private.npz');V=Z['world'];S=Z['station'];C=Z['color'].astype(float)/255.;N=Z['count'];G=(C@np.array([.2126,.7152,.0722]));bg=percentile_filter(G,75,size=(55,1),mode='nearest');ratio=G/np.maximum(bg,.05)
P=json.loads((R/'original-corridor-middle-paving-continuous-band-windows-private.json').read_text());selected=[];rejected=[]
proof=Image.open(R/'original-corridor-middle-paving-continuous-source-atlas-private.png').convert('RGB');d=ImageDraw.Draw(proof)
def linear(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
for k,q in enumerate(P):
 steps=[];sources=[];colors=[]
 for y in range(34,170,2):
  center=np.interp(y,[40,150],q['centerAtlasSamples']);a=max(0,int(center-18));b=min(len(S)-1,int(center+18))
  z=np.where((ratio[a:b+1,y]<.83)&(N[a:b+1,y]>=3))[0]+a
  if not len(z):continue
  runs=np.split(z,np.where(np.diff(z)>1)[0]+1);valid=[v for v in runs if 4<=len(v)<=33 and abs(v.mean()-center)<12]
  if not valid:continue
  run=min(valid,key=lambda v:abs(v.mean()-center));i,j=run[0],run[-1]
  edge0=(V[i,y]+V[max(0,i-1),y])/2;edge1=(V[j,y]+V[min(len(S)-1,j+1),y])/2;steps.append((y,int(i),int(j)));sources.append((edge0[:2],edge1[:2]))
  inn=C[run[1:-1],y];outer=np.r_[C[max(0,i-12):max(0,i-5),y],C[min(len(S)-1,j+5):min(len(S),j+13),y]]
  if len(outer)>3 and len(inn)>2:colors.append(np.median(linear(inn),axis=0)/np.maximum(np.median(linear(outer),axis=0),.01))
 if len(sources)<30:
  rejected.append(dict(index=k,supportRows=len(sources),reason='insufficient cross-deck support'));continue
 W=np.array(sources);norms=[]
 for i in (0,1):
  x=W[:,i];_,_,v=np.linalg.svd(x-x.mean(0),full_matrices=False);norms.append(v[-1])
 if np.dot(*norms)<0:norms[1]*=-1
 n=np.mean(norms,axis=0);n/=np.linalg.norm(n);offsets=np.median(W@n,axis=0);res=np.abs(W@n-offsets[None]);width=float(abs(np.diff(offsets)[0]));med=float(np.median(res));span=float(np.ptp(W[:,0]@np.array([-n[1],n[0]])));rr=np.median(colors,axis=0) if colors else np.array([.45]*3)
 if not(.22<width<1.65 and med<.20 and span>5 and np.all((rr>.10)&(rr<.86))):
  rejected.append(dict(index=k,supportRows=len(sources),widthM=width,medianResidualM=med,spanM=span,relativeRGB=rr.tolist(),reason='physical source coherence gate'));continue
 selected.append(dict(index=k,normal=n.tolist(),edgeOffsets=offsets.tolist(),widthM=width,medianEdgeResidualM=med,crossDeckSpanM=span,supportRows=len(sources),relativeLinearRGB=rr.tolist(),sourceEdgeSamples=steps))
 for y,i,j in steps:d.point((i,y),fill='#12ff48');d.point((j,y),fill='#12ff48')
 d.text((int(q['centerAtlasSamples'][0])-6,22),str(k),fill='#f8fffa')
rec=dict(selected=selected,rejected=rejected,sourceTrainingOnly=True,limits='Physical line fit of continuous training-only corroborated atlas. Full whole-photo heldout source evaluation still required; no atlas applied.')
(R/'original-corridor-middle-paving-continuous-band-fit-private.json').write_text(json.dumps(rec,indent=2));proof.save(R/'original-corridor-middle-paving-continuous-band-fit-proof-private.jpg',quality=95)
print('selected',[(q['index'],round(q['widthM'],2),round(q['medianEdgeResidualM'],3),round(q['crossDeckSpanM'],1),q['supportRows'])for q in selected]);print('rejected',rejected)
