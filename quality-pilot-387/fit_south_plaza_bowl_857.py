"""Fit actual circular installation bowl to independently observed rim
contours in five training views. Match points to projected circle, not
assume that arbitrary ellipse points correspond across cameras. One
whole training view withheld from fit for geometry check. No evaluation
photo colors. Individual curved surround remains separately inferred."""
import numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/south-plaza-structure-856')
M={q['key']:q for q in json.load(open(p/'manifest-private.json'))['sources']}
# Manually observed rim samples (1500? actual 1152x864 perspective grid).
# Only points where the gold ring edge is visible, no foliage/lamps.
top={
 'view-175':[[540,401],[553,394],[576,390],[604,389],[637,391],[660,397],[664,402],[644,408],[610,412],[576,415],[548,411]],
 'view-183':[[536,395],[558,388],[585,386],[614,386],[644,390],[666,399],[658,406],[639,410],[604,414],[574,414]],
 'view-191':[[515,396],[527,389],[550,383],[579,381],[615,381],[646,385],[665,393],[665,401],[646,407],[619,412],[583,414],[548,413],[523,407]],
 'view-223':[[503,400],[515,394],[538,390],[565,391],[588,395],[604,400],[600,409],[574,414],[547,413],[521,409]],
 'view-231':[[506,402],[518,397],[533,394],[555,396],[577,398],[604,405],[609,408],[597,413],[573,416],[552,416]]
}
bot={
 'view-175':[[541,426],[547,438],[567,445],[591,446],[615,442],[631,435]],
 'view-183':[[542,443],[565,453],[589,455],[620,449],[639,442],[655,430]],
 'view-191':[[516,435],[528,448],[551,455],[578,459],[609,457],[637,448],[655,439]],
 'view-223':[[529,433],[548,440],[573,444],[591,440]],
 'view-231':[[544,436],[567,443],[589,444],[603,437]]
}
angles=np.linspace(0,2*np.pi,720,endpoint=False)
def ring(a):
 x,z,y,rad=a[:4];sx,sz=a[4:] if len(a)==6 else (0.,0.)
 dx=rad*np.cos(angles);dz=rad*np.sin(angles)
 return np.stack([x+dx,y+sx*dx+sz*dz,z+dz],-1)
def proj(P,key):
 q=M[key];v=(P-q['cameraWorldM'])@np.array(q['rotationWorldToCamera']).T;return (v[:,:2]/np.maximum(v[:,2:],.1))*q['focalPx']+np.array(q['imageSize'])/2
def dist(a,key,obs):
 UV=proj(ring(a),key);D=np.linalg.norm(np.array(obs)[:,None,:]-UV[None,:,:],axis=-1);return np.min(D,axis=1)
keys=[k for k in top if k!='view-231']
# For the two unobstructed full rims, impose observed left/right extrema.
# A one-way nearest contour alone admits a much larger tangential ellipse.
bounds_px={'view-175':[540,663,389,415],'view-191':[515,666,381,415]}
def extrema(a,k,box):
 uv=proj(ring(a),k);pred=[uv[:,0].min(),uv[:,0].max(),uv[:,1].min(),uv[:,1].max()]
 return (np.array(pred)-box)*2.5
def residual(a):return np.concatenate([dist(a,k,top[k]) for k in keys]+[extrema(a,k,q) for k,q in bounds_px.items()])
solutions=[least_squares(residual,[x,z,y,r,-.2,0.],bounds=([-25,180,-7,1,-.65,-.65],[38,240,9,8,.65,.65]),loss='soft_l1',f_scale=2,max_nfev=500) for x in [5,15] for z in [207] for y in [0] for r in [3.,5.]]
a=min(solutions,key=lambda a:a.cost).x
# Lower apparent rim using front arc only: fit its height and radius with
# top center fixed, accepting sparse visible source points.
def resid2(b):
    R=[a[0],a[1],b[0],b[1],b[2],b[3]]
    # Bottom ellipse partly obscured, but visible lower left/right of
    # the 191 gold cylindrical band and its width relative to top.
    uv=proj(ring(R),'view-191');p=uv[:,0]
    minHeight=a[2]-b[0]-np.linalg.norm(a[3]*a[4:]-b[1]*b[2:])
    return np.concatenate([dist(R,k,bot[k]) for k in keys]+[np.array([p.min()-518,p.max()-663])*2.0,np.array([max(0.,.35-minHeight)*60.])])
fit=least_squares(resid2,[a[2]-1,a[3]*.92,a[4],a[5]],bounds=([a[2]-5,a[3]*.75,-.65,-.65],[a[2]-.2,a[3]*1.02,.65,.65]),loss='soft_l1',f_scale=2,max_nfev=600).x
res={'topRingCenterWorldM':[float(a[0]),float(a[2]),float(a[1])],'topRadiusM':float(a[3]),'topRimPlaneSlopeXZ':a[4:].tolist(),'lowerRingHeightM':float(fit[0]),'lowerRadiusM':float(fit[1]),'lowerRimPlaneSlopeXZ':fit[2:].tolist(),'bowlHeightM':float(a[2]-fit[0]),'minimumRimSeparationM':float(a[2]-fit[0]-np.linalg.norm(a[3]*a[4:]-fit[1]*fit[2:])),'fitViews':keys,'reservedGeometryView':'view-231','topTrainingMedianPx':float(np.median(np.concatenate([dist(a,k,top[k]) for k in keys]))),'fullRimExtentConstraintsAt1152Px':bounds_px,'topReservedMedianPx':float(np.median(dist(a,'view-231',top['view-231']))),'bottomTrainingMedianPx':float(np.median(np.concatenate([dist([a[0],a[1],*fit],k,bot[k]) for k in keys]))),'bottomReservedMedianPx':float(np.median(dist([a[0],a[1],*fit],'view-231',bot['view-231']))),'limits':'Manual visible rim points, fit tilted circular plan rim and tapered lower apparent ring to actual calibrated source views. Reserved training geometry view not a wholly held-out evaluation photo. Central gold bowl capture-era installation; actual surround design, material and lower support not yet measured.'}
print(json.dumps(res,indent=2));(p/'bowl-857-public.json').write_text(json.dumps(res,indent=2));(p/'bowl-857-observations-private.json').write_text(json.dumps({'top':top,'bottom':bot},indent=2))
panel=Image.new('RGB',(1152,5*455),(20,20,20));draw=ImageDraw.Draw(panel)
for j,key in enumerate(top):
 im=Image.open(p/(key+'.jpg')).convert('RGB');d=ImageDraw.Draw(im)
 for v in [proj(ring(a),key),proj(ring([a[0],a[1],*fit]),key)]:
  d.line([tuple(x) for x in v],fill='#00ffcc',width=2)
 for point in top[key]+bot[key]:
  x,y=point;d.ellipse((x-3,y-3,x+3,y+3),outline='white',width=2)
 crop=im.crop((350,320,925,545)).resize((1150,450));panel.paste(crop,(0,j*455));draw.text((10,j*455+5),key+(' (reserved geometry)' if key=='view-231' else ' (fit)'),fill='white',stroke_width=1,stroke_fill='black')
panel.save(p/'bowl-857-fit-proof-private.jpg',quality=94)
