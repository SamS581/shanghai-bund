"""Recover the lower Pearl sphere's decorative porthole ring from explicitly
marked close training photos. Source points refined locally to dark circular
contrast, intersected with the existing fixed sphere. Repeated angular pitch
inferred independently per view, then a robust lattice model. No reserve
colors used. Due pano stitching/source alignment, only approximate pattern."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387/north-context-mapillary-1214/historic-opposite-1269');M={q['index']:q for q in json.load(open(p/'manifest-private.json'))};R=json.load(open(p/'pearl-registration-1275-private.json'));Q={q['index']:q for q in R['rows']};center=np.asarray(R['centersXYZ'][1]);rad=R['radiiM'][1]
# Coordinates are approximate marked porthole centers on 750x620 crop sheet;
# source crop native extents 460x400, centered as documented.
A={21:[[208,395],[231,384],[253,376],[277,367],[308,359],[338,353],[372,350],[408,350],[441,354],[473,358],[500,366],[524,373],[543,384],[558,395]],
42:[[176,362],[199,347],[237,335],[275,327],[316,322],[362,325],[405,329],[450,335],[488,345],[520,359],[549,375],[570,391]],
54:[[145,370],[166,354],[191,337],[220,326],[260,319],[307,316],[351,317],[396,318],[438,322],[478,327],[514,340],[550,352],[578,372],[604,388]],
61:[[145,368],[169,343],[203,326],[243,313],[287,303],[339,301],[389,303],[442,308],[487,318],[527,335],[563,349],[590,364],[612,383]]}
def norm(a):return a/np.linalg.norm(a)
def intersect(q,uv):
 t=(uv[0]/5660-.5)*2*np.pi;e=(.5-uv[1]/2830)*np.pi;a=np.array([np.sin(t)*np.cos(e),np.sin(e),-np.cos(t)*np.cos(e)]);rr=np.asarray(q['panoToWorld'])@a;C=np.asarray(q['cameraWorldM']);D=C-center;b=float(D@rr);c=float(D@D-rad*rad);det=b*b-c
 if det<0:return None
 t=-b-np.sqrt(det);P=C+t*rr;V=norm(P-center);return float(np.arctan2(V[2],V[0])),float(np.arcsin(V[1]))
rows=[];proof=Image.new('RGB',(1000,450*4),'#222')
for j,(i,marks) in enumerate(A.items()):
 q=Q[i];assert q['role']=='train-candidate';im=Image.open(p/M[i]['file']).convert('RGB');c=q['observedQuarterNative'][4];x0=int(c[0]*4-230);y0=int(c[1]*4-200);crop=np.array(im.crop((x0,y0,x0+460,y0+400)),'f4')/255;lum=crop@np.array([.2126,.7152,.0722]);contrast=gaussian_filter(lum,5)-gaussian_filter(lum,1.2);points=[]
 for X,Y in marks:
  x=int(X*460/750);y=int(Y*400/620);a=contrast[max(0,y-9):y+10,max(0,x-9):x+10];dy,dx=np.unravel_index(a.argmax(),a.shape);u=x-9+dx;v=y-9+dy
  z=intersect(q,[u+x0,v+y0]);
  if z is not None:points.append({'uvNative':[int(u+x0),int(v+y0)],'thetaLatRad':list(z),'contrast':float(a.max())})
 # unwrap in original click order; some far-edge points become ambiguous.
 angles=np.unwrap([z['thetaLatRad'][0] for z in points]);lat=np.array([z['thetaLatRad'][1] for z in points]);step=np.abs(np.diff(angles));good=(step>.045)&(step<.50);med=float(np.median(step[good])) if np.any(good) else None
 rows.append({'index':i,'points':points,'medianAngularPitchRad':med,'medianLatitudeRad':float(np.median(lat)),'latitudeIQR':np.percentile(lat,[25,75]).tolist(),'individualStepsRad':step.tolist()})
 pic=Image.fromarray(np.uint8(crop*255));dr=ImageDraw.Draw(pic)
 for z in points:
  x,y=z['uvNative'];x-=x0;y-=y0;dr.ellipse((x-4,y-4,x+4,y+4),outline='lime',width=1)
 pic=pic.resize((500,420));proof.paste(pic,(0,j*450));ImageDraw.Draw(proof).text((505,j*450+4),str(i)+' | '+str(len(points))+' points\nmedian pitch '+str(round(med or 0,3))+' rad\nmedian latitude '+str(round(float(np.median(lat)),3))+' rad',fill='white')
 print(i,len(points),med,np.median(lat),flush=True)
meds=[r['medianAngularPitchRad'] for r in rows if r['medianAngularPitchRad']];pitch=float(np.median(meds));lat=float(np.median([r['medianLatitudeRad'] for r in rows]));rep={'sourceViewCount':len(rows),'pointCount':sum(len(z['points']) for z in rows),'medianAngularPitchRad':pitch,'candidateFullCircumferenceCount':round(2*np.pi/pitch),'medianLatitudeRad':lat,'perViewPitchRad':meds,'perViewLatitudeRad':[r['medianLatitudeRad'] for r in rows],'limits':'Model-derived porthole ring; source camera stitching and silhouette registration errors, especially geometric latitude differences. Full count inferred from angular pitch, not direct survey. Source colors not used in geometry fit; no contemporary illumination claim.'};(p/'pearl-porthole-ring-1277-public.json').write_text(json.dumps(rep,indent=2));(p/'pearl-porthole-ring-1277-private.json').write_text(json.dumps(rows,indent=2));proof.save(p/'pearl-porthole-1277-proof-private.jpg',quality=94);print(rep)
