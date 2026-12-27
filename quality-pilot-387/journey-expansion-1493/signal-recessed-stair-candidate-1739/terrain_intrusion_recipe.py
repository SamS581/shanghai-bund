"""Optional localized non-destructive clipping for actual obstructing old terrain only.
DO NOT use until root verifies BJH/BVH intrusion in exact old terrain object.
Input export V/F/M; output source triangle+barycentric per kept fragment.
No other objects touched. Requires explicit --confirmed-bvh-intrusion and exact object name.
"""
from pathlib import Path
import numpy as np,json,argparse
P=Path(__file__).resolve().parent
def clip(poly,coords,normal,d,inside):
 if not poly:return []
 out=[];prev=poly[-1];dist=float((prev@coords)@normal-d);in0=(dist<=1e-10)if inside else(dist>=-1e-10)
 for cur in poly:
  d2=float((cur@coords)@normal-d);in1=(d2<=1e-10)if inside else(d2>=-1e-10)
  if in0!=in1 and abs(dist-d2)>1e-15:out.append(prev+(cur-prev)*dist/(dist-d2))
  if in1:out.append(cur)
  prev,dist,in0=cur,d2,in1
 return out
def tris(poly):
 return [np.array([poly[0],poly[j],poly[j+1]])for j in range(1,len(poly)-1)]if len(poly)>=3 else []
def area(q):return np.linalg.norm(np.cross(q[1]-q[0],q[2]-q[0]))*.5
def main():
 ap=argparse.ArgumentParser();ap.add_argument('terrain_npz');ap.add_argument('output_npz');ap.add_argument('--object-name',required=True);ap.add_argument('--confirmed-bvh-intrusion',action='store_true');args=ap.parse_args()
 assert args.confirmed_bvh_intrusion and args.object_name=='1656 continuous graded mapped terrain','Only exact audited underlying terrain object may use this recipe'
 D=json.load(open(P/'stair-mesh-public.json'));d=D['sourceFit'];q=d['q'];s0,s1,s2,s3,s4=q[::2][:5];t0,t1=d['mouthTrainMedianT'];o=np.array(d['originXZ']);a=np.array(d['axisSouthXZ']);n=np.array(d['axisRiverXZ']);Y0=D['gradeJoin']['existingTopY'];Y1=q[3];Y3=q[7];N1=D['upperFlight']['count'];N2=D['lowerFlight']['count']
 z=np.load(args.terrain_npz);V,F,M=z['V'],z['F'],z['M'];XZ=V[:,[0,2]]-o;xyz=np.column_stack([XZ@a,XZ@n,V[:,1]]);tri=V[F];stf=xyz[F]
 # Piecewise exact floor prism subtraction. Vertical ceiling simply max old grade+small
 # tolerance, so terrain or geometry far above represented promenade remains untouched.
 floor_intervals=[]
 for sa,sb,ya,yb,N in [(s0,s1,Y0,Y1,N1),(s2,s3,Y1,Y3,N2)]:
  ss=np.linspace(sa,sb,N+1);yy=np.linspace(ya,yb,N+1)
  floor_intervals+=[(ss[j],ss[j+1],yy[j+1])for j in range(N)]
 floor_intervals += [(s1,s2,Y1),(s3,s4,Y3)]
 ceiling=-1.60 # conservative slightly above highest old upper path Y -1.76
 out=[];bb=[];removed=0.;remaining=0.;unchanged=0;changed=0
 for i,(v,c) in enumerate(zip(tri,stf)):
  pieces=[list(np.eye(3))];affected=False;rem=0.
  for sa,sb,yfloor in floor_intervals:
   if c[:,0].max()<sa or c[:,0].min()>sb or c[:,1].max()<t0 or c[:,1].min()>t1 or c[:,2].max()<yfloor+.035 or c[:,2].min()>ceiling:continue
   planes=[(np.array([-1.,0,0]),-sa),(np.array([1.,0,0]),sb),(np.array([0,-1.,0]),-t0),(np.array([0,1.,0]),t1),(np.array([0,0,-1.]),-(yfloor+.035)),(np.array([0,0,1.]),ceiling)]
   new=[]
   for p in pieces:
    ext=[];inside=p
    for normal,dv in planes:
     ext.append(clip(inside,c,normal,dv,False));inside=clip(inside,c,normal,dv,True)
     if not inside:break
    ar=sum(area(b@v)for b in tris(inside))
    if ar>1e-9:rem+=ar;affected=True;new.extend([x for x in ext if len(x)>=3])
    else:new.append(p)
   pieces=new
  if not affected:out.append(i);bb.append(np.eye(3));remaining+=area(v);unchanged+=1;continue
  changed+=1;removed+=rem
  for p in pieces:
   for b in tris(p):
    ar=area(b@v)
    if ar>1e-10:out.append(i);bb.append(b);remaining+=ar
 old=sum(area(v)for v in tri);assert abs(old-removed-remaining)<1e-5
 out=np.array(out,np.int32);bb=np.array(bb);np.savez_compressed(args.output_npz,sourceTriangle=out,barycentric=bb,material=M[out])
 print(json.dumps({'oldTriangles':len(F),'unchangedTriangles':unchanged,'changedTriangles':changed,'remainingTriangles':len(out),'removedAreaM2':removed,'areaResidual':abs(old-removed-remaining),'scope':'only above local stair floor +35mm and below -1.60m within exact source-supported rectangle; explicit actual terrain object BVH approval required'},indent=2))
if __name__=='__main__':main()
