from crop_context import *
import crop_context as cc
cc.F=850;target=[191.,-5.5,546.8]
src=P/'signal-lower-planter-candidate';allpose=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));r=json.load(open(O/'local-grade-geometry-v1-public.json'));coef=r['gradePlaneXZSlopeIntercept'];cent=r['gradePlaneCenterXYZ'];hull=np.array(r['hullXZ']);pts=json.load(open(O/'grade-tracks-private.json'))['fits']
def pos(xz):return np.r_[xz[0],coef[0]*(xz[0]-cent[0])+coef[1]*(xz[1]-cent[2])+coef[2],xz[1]]
out={}
for i in [82,87,92,97]:
 o=allpose[i];c=np.array(o['candidateCameraLocalM']);im=Image.open(src/f'bench-whole-{i}-private.jpg').copy();dr=ImageDraw.Draw(im);hp=[tuple(project(c,pos(xz),target))for xz in hull];dr.line(hp+[hp[0]],fill='lime',width=2)
 rows={}
 for j,(k,v) in enumerate(pts.items()):
  xz=np.array(v['xyz'])[[0,2]];q=project(c,pos(xz),target);x,y=q;dr.ellipse((x-3,y-3,x+3,y+3),outline='magenta',width=2);dr.text((x+4,y+2),str(j),fill='white');rows[k]=q.tolist()
 im.save(O/f'grade-whole-overlay-{i}-private.jpg',quality=94);out[i]=rows
(O/'grade-whole-projections-private.json').write_text(json.dumps(out,indent=2))
