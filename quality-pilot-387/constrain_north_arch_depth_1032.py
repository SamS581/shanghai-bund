"""Restrict ambiguous north crown visual hull with independent stereo depth
and actual geographic footprints. Candidate hull only; no rendered scene
changes until exact existing object geometry and reserved silhouette verified."""
import json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree,ConvexHull
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent;d=p/'north-context-1016';s=p/'north-city-native-1023';Q={q['name']:q for q in json.load(open(d/'views-1016-private.json'))};rep=json.load(open(d/'arch-hull-1028-public.json'));H=np.load(d/'arch-hull-1028-private.npz')['xyz'];P=[];A=[]
for i,f in enumerate(sorted(s.glob('*-depth-private.npz'))):
 a=np.load(f);h,w=a['depth'].shape;y,x=np.where(a['crossSupported']);ray=np.stack(((x+.5-w/2)/float(a['F']),(y+.5-h/2)/float(a['F']),np.ones_like(x)),axis=-1)@a['R'];P.append(a['C']+ray*a['depth'][y,x,None]);A.append(np.full(len(x),i))
P=np.concatenate(P);A=np.concatenate(A);dist,_=cKDTree(H).query(P);ok=dist<1.5;R=P[ok];J=A[ok];assert len(R)>100
# Main near-front mode from training point histogram, not nearest footprint.
hist,bins=np.histogram(R[:,2],np.arange(-840,-660,4));peak=float((bins[hist.argmax()]+bins[hist.argmax()+1])/2)
main=(abs(R[:,2]-peak)<22);X=R[main];K=J[main];assert len(X)>200
lo=np.percentile(X,5,axis=0);hi=np.percentile(X,95,axis=0)
# Additional rear extent is explicitly inferred; not directly captured.
zmin=lo[2]-13;zmax=hi[2]+3.0;p95height=hi[1];top=max(p95height+2.2,117.0);xmin=lo[0]-6;xmax=hi[0]+6
clipped=H[(H[:,2]>=zmin)&(H[:,2]<=zmax)&(H[:,0]>=xmin)&(H[:,0]<=xmax)&(H[:,1]<=top)]
assert len(clipped)>100
hull=ConvexHull(clipped);v=clipped[hull.vertices];hull=ConvexHull(v);F=hull.simplices
# Orient triangular faces outwards for later Blender import.
center=v.mean(0);f=[]
for row in F:
 a,b,c=v[row];f.append(row.tolist() if np.dot(np.cross(b-a,c-a),a-center)>0 else row[[0,2,1]].tolist())
def silhouette(P,q):
 a=(P-q['C'])@np.array(q['R']).T;uv=a[:,:2]/a[:,2:]*q['F']+np.array(q['shape'][::-1])/2;h=ConvexHull(uv);return uv[h.vertices]
def mask(poly,shape):
 h,w=shape;im=Image.new('L',(w,h));ImageDraw.Draw(im).polygon([tuple(x) for x in poly],fill=255);return np.array(im)>0
train=[];grid=Image.new('RGB',(1800,640*4));ft=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17)
for i,(k,poly) in enumerate(rep['trainingPolygons'].items()):
 q=Q[k];uv=silhouette(v,q);a=mask(poly,q['shape']);b=mask(uv,q['shape']);train.append({'case':k,'silhouetteIoU':float((a&b).sum()/max(1,(a|b).sum())),'sourcePixels':int(a.sum()),'projectedPixels':int(b.sum())})
 im=Image.open(d/(k+'-private.png')).convert('RGB');draw=ImageDraw.Draw(im);draw.line(poly+[poly[0]],fill='yellow',width=2);pts=[tuple(x) for x in uv];draw.line(pts+[pts[0]],fill='cyan',width=2);draw.text((4,4),k+' yellow source / cyan depth-bounded hull',fill='white',font=ft,stroke_width=2,stroke_fill='black');grid.paste(im,(900*(i%2),640*(i//2)))
grid.save(d/'arch-depth-hull-1032-proof-private.jpg',quality=91)
out={'strictHullStereoSamplesWithin1_5M':int(ok.sum()),'mainDepthModeM':peak,'mainModeSamples':int(main.sum()),'mainModePerAnchor':[int((K==j).sum()) for j in sorted(set(K))],'mainMode5th95thWorldM':[lo.tolist(),hi.tolist()],'candidateBoundsM':[v.min(0).tolist(),v.max(0).tolist()],'vertices':len(v),'triangles':len(F),'trainingSilhouettes':train,'meanTrainingIoU':float(np.mean([r['silhouetteIoU'] for r in train])),'limits':'Seven-view strict visual hull constrained by training stereo main depth mode, 13m explicitly inferred rear extent. Convex closed candidate, not exact structure. Actual existing map geometry and independent reserve validation required.'}
(d/'arch-depth-hull-1032-public.json').write_text(json.dumps(out,indent=2));(d/'arch-depth-hull-1032-geometry-private.json').write_text(json.dumps({'V':v.tolist(),'F':f}));print(out)
