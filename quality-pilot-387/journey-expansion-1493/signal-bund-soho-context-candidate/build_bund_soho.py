import numpy as np,json,xml.etree.ElementTree as E
from scipy.optimize import least_squares
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-bund-soho-context-candidate';a=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=a['C'];r=E.parse(J/'signal-tower-daylight-candidate-1709/source163-context-audit-private/journey-corridor.osm').getroot();n={q.get('id'):(float(q.get('lon')),float(q.get('lat')))for q in r.findall('node')};st=np.array([.4817454064859616,.876311225153299]);fw=np.array([st[0],.02,st[1]]);fw/=np.linalg.norm(fw);ri=np.cross(fw,[0,1,0]);ri/=np.linalg.norm(ri);up=np.cross(ri,fw)
def poly(id):
 w=r.find(f"way[@id='{id}']");q=np.array([n[x.get('ref')]for x in w.findall('nd')]);return (q[:-1]-[121.48613468143118,31.239699856274573])*[95183.2,-111324.7]
def proj(xz,h,i):
 q=np.column_stack([xz[:,0],np.full(len(xz),h),xz[:,1]])-C[i];d=q@fw;return np.column_stack([500+580*(q@ri)/d,325-580*(q@up)/d])
marks={62:[[489,133],[570,130]],63:[[482,130],[565,128]],64:[[479,130],[561,127]],65:[[479,129],[562,127]],66:[[481,125],[565,122]],67:[[481,124],[566,121]],68:[[480,123],[567,120]],69:[[481,122],[568,119]],70:[[484,120],[573,117]]}
A=poly('1287050297');cen=A.mean(0);train=[62,64,66,68];reserve=[63,65,67,69,70]
def pose(p):return (A-cen)*p[3]+cen+p[:2]
def pred(p,i):return proj(pose(p)[[1,0]],p[2]-3.43,i)
def resid(p):return np.r_[np.concatenate([(pred(p,i)-marks[i]).ravel() for i in train]),p[:2]/4,(p[2]-132)/8,(p[3]-1)/.07]
p=least_squares(resid,[0,0,130,1],bounds=([-10,-10,116,.86],[10,10,136,1.14]),loss='soft_l1',f_scale=2,max_nfev=1000).x
for i in marks:print(i,marks[i],pred([0,0,135.58,1],i).round(1),pred(p,i).round(1),np.linalg.norm(pred(p,i)-marks[i],axis=1).round(2))
print('fit',p,'train',np.median(np.concatenate([np.linalg.norm(pred(p,i)-marks[i],axis=1)for i in train])),'holdout',np.median(np.concatenate([np.linalg.norm(pred(p,i)-marks[i],axis=1)for i in reserve])))
from PIL import Image,ImageDraw
import hashlib
# Each facade is constructed in its own wall-aligned coordinates.
# A dark opaque inset field, pale outer stone jambs, projecting narrow stone fins,
# muted slab/spandrel strips and a thick uninterrupted roof frame.
Q=pose(p); ground=-3.43; roof=ground+p[2]
V=[];F=[];M=[]
def box(o,u,v,w,mat):
    a=len(V)
    o,u,v,w=map(np.asarray,(o,u,v,w))
    V.extend([o+u*i+v*j+w*k for k in (0,1) for j in (0,1) for i in (0,1)])
    quads=((0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5))
    for x,y,z,t in quads:
        F.extend([(a+x,a+y,a+z),(a+x,a+z,a+t)]);M.extend((mat,mat))
palette=[
 {"name":"stone-pale-limestone","base_color_linear":[.58,.55,.49],"roughness":.72,"metallic":0},
 {"name":"recessed-smoky-glass","base_color_linear":[.13,.16,.18],"roughness":.3,"metallic":.25},
 {"name":"dark-glazed-spandrel","base_color_linear":[.085,.095,.1],"roughness":.45,"metallic":.15},
 {"name":"warm-selected-interior","base_color_linear":[.42,.30,.15],"roughness":.5,"metallic":0,"emission_color_linear":[.35,.18,.05],"emission_strength":.2},
 {"name":"roof-stone","base_color_linear":[.39,.37,.32],"roughness":.8,"metallic":0},
]
# Base mass with independent material; face corners form a physical volume.
q3=np.column_stack([Q[:,0],np.full(4,ground),Q[:,1]])
box(q3[0],q3[1]-q3[0],q3[3]-q3[0],[0,p[2],0],1)
# Roof cap and upper termination bounded by the actual fitted polygon.
box(q3[0]+[0,p[2]-6.4,0],q3[1]-q3[0],q3[3]-q3[0],[0,6.4,0],0)
rng=np.random.default_rng(297)
side_records=[]
for i in range(4):
    start=q3[i]; end=q3[(i+1)%4]; e=end-start;L=np.linalg.norm(e);u=e/L
    out=(start+end)/2-q3.mean(0);out-=u*(out@u);out/=np.linalg.norm(out)
    n=max(7,round(L/4.1));bay=L/n
    def strip(x,z,width,height,depth,mat,offset=.02):
        box(start+u*x+[0,z,0]+out*offset,u*width,[0,height,0],out*depth,mat)
    # Rectilinear jambs and strong vertical rhythm, based on source appearance.
    body=p[2]-6.4
    strip(0,0,1.65,body,.36,0);strip(L-1.65,0,1.65,body,.36,0)
    for j in range(1,n):
        strip(j*bay-.28,0,.56,body,.25,0)
    floor_count=round((body-4)/3.95);spacing=(body-4)/floor_count
    for k in range(1,floor_count):
        z=2+k*spacing;strip(1.65,z,L-3.3,.35,.06,2)
        for j in range(n):
            if rng.random()<.06:
                lo=max(1.68,j*bay+.33);hi=min(L-1.68,(j+1)*bay-.33)
                if hi-lo>.6:strip(lo,z+.39,hi-lo,spacing-1.06,.025,3,.035)
    side_records.append({"side":i,"length_m":float(L),"inferred_bays":n,"inferred_floor_strips":floor_count,"spacing_m":spacing})
# Use outward normal winding per box geometry, irrespective local handedness.
V=np.array(V);F=np.array(F,np.int32);M=np.array(M,np.int16)
for i in range(0,len(F),12):
    ids=F[i:i+12];cf=V[np.unique(ids)].mean(axis=0)
    for j,face in enumerate(ids):
        t=V[face];n=np.cross(t[1]-t[0],t[2]-t[0])
        if n@(t.mean(0)-cf)<0:F[i+j]=face[[0,2,1]]
area=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1)/2
assert min(area)>1e-8
np.savez_compressed(D/'bund-soho-0297-mesh.npz',vertices=V.astype('f4'),triangles=F,material_ids=M)
# Private proof, only marks/lines over licensed training-reserved source views.
thumbs=[]
errors={}
for row in marks:
    xy=pred(p,row);old=pred([0,0,135.58,1],row);actual=np.asarray(marks[row])
    err=np.linalg.norm(xy-actual,axis=1)
    errors[str(row)]={"split":"fit" if row in train else "fit-local-reserve", "marked_px":actual.tolist(),"fitted_px":xy.tolist(),"fitted_error_px":err.tolist(),"unfitted_135_58m_error_px":np.linalg.norm(old-actual,axis=1).tolist()}
    src=Image.open(D/f'source{row}-south-private.jpg').convert('RGB')
    arr=np.asarray(src)
    # Sample appearance only (not intrinsic reflectance); overlapping crop positions.
    l,r=map(int,sorted(actual[:,0]-380));y=int(round(actual[:,1].mean()))
    block=arr[y+11:y+68,l+12:r-12]
    cap=arr[y+3:y+9,l+9:r-9]
    errors[str(row)]["source_RGB_appearance_median_cap"]=np.median(cap.reshape(-1,3),axis=0).round(1).tolist()
    errors[str(row)]["source_RGB_appearance_median_body"]=np.median(block.reshape(-1,3),axis=0).round(1).tolist()
    dr=ImageDraw.Draw(src)
    for pts,col in [(old,'red'),(xy,'lime'),(actual,'white')]:
        pts=pts-[380,0];dr.line([tuple(x) for x in pts],fill=col,width=1)
        for x,y in pts:dr.ellipse((x-2,y-2,x+2,y+2),outline=col,width=1)
    dr.rectangle((0,0,260,21),fill='black')
    dr.text((5,4),f'{row}: {errors[str(row)]["split"]} {err.mean():.1f}px',fill='white')
    thumbs.append(src)
sheet=Image.new('RGB',(780,1035))
for i,im in enumerate(thumbs):sheet.paste(im,((i%3)*260,(i//3)*345))
sheet.save(D/'roof-overlay-private.jpg',quality=91)
ids=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
record={"scope":"isolated provisional Bund SOHO tall mass only; x east y up z south; does not replace nearby buildings","OSM_way":"1287050297","OSM_license":"ODbL","identity_confidence":"group high; individual numbered tower designation unverified","evidence_urls":["https://www.sohochina.com/project.aspx?projectid=11","https://www.gmp.de/cn/projects/669/bund-soho"],"site_verified_design":"four towers together, developer height range 60–135m; pale stone and glazing/vertical articulations. Individual exact height and all-side façade grid not verified.","coordinate_frame":"current corrected local scene","base_grade_m":ground,"conditional_fit":{"height_m":float(p[2]),"translation_xz_m":p[:2].tolist(),"footprint_scale":float(p[3]),"original_polygon_xz":A.tolist(),"fitted_polygon_xz":Q.tolist(),"fit_rows":train,"reserved_rows":reserve,"median_fit_px":float(np.median(np.concatenate([np.linalg.norm(pred(p,i)-marks[i],axis=1)for i in train]))),"median_reserved_px":float(np.median(np.concatenate([np.linalg.norm(pred(p,i)-marks[i],axis=1)for i in reserve]))),"median_unfitted_135_58m_reserved_px":float(np.median(np.concatenate([np.linalg.norm(pred([0,0,135.58,1],i)-marks[i],axis=1)for i in reserve]))),"camera_px":{"resolution":[1000,650],"focal_px":580,"forward_xyz":fw.tolist()}},"rows":errors,"material_palette":palette,"sides":side_records,"mesh":{"vertices":len(V),"triangles":len(F),"min_area_m2":float(area.min()),"sha256":hashlib.sha256((D/'bund-soho-0297-mesh.npz').read_bytes()).hexdigest()},"limitations":["Local reserved views are taken from existing TRAINING population, not global whole-photo holdouts; nearby camera baselines and hand-marked roof edge only.","Original panorama pixels and proof contact sheet remain private; mesh has entirely procedural colors, no photograph embedded.","The glazing width, floor rhythm and side/back patterns are estimated based on source appearance; only roof edge validated; not a measured structural floor plan or legally precise survey.","Existing neighboring wing 1287050298 partly obscured; not modified. Avoid removing nearby other mapped structures."]}
(D/'aggregate-audit.json').write_text(json.dumps(record,indent=2))
print(record['mesh'],record['conditional_fit'])
from datetime import datetime,timezone
for i in marks:
    mid=ids[i]['id']
    info=json.load(open(J/'original-panoramas-1497'/f'{mid}-metadata-private.json'))
    source=info['metadata']
    record["rows"][str(i)]["source"]={"image_id":mid,"url":f"https://www.mapillary.com/app/?pKey={mid}","capture_utc":datetime.fromtimestamp(source['captured_at']/1000,timezone.utc).isoformat(),"license":info['license'],"creator":source['creator']['username'],"original_sha256":info['sha256'],"size":info['size'],"dataset_split":info['role']}
(D/'aggregate-audit.json').write_text(json.dumps(record,indent=2))
