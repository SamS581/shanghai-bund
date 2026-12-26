"""Nearby dusk sky and actual mapped two-way street geometry.
Sky-only input from calibrated training captures, separate sky-fit
checks. Road center lines and 3 lanes per carriageway from OSM tags;
physical lane width and paint are illustrative until local survey."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import numpy as np,json,cv2,pyarrow.parquet as pq,struct,xml.etree.ElementTree as ET,warnings
from scipy.ndimage import gaussian_filter
from PIL import Image
warnings.filterwarnings('ignore',message='All-NaN slice encountered');cv2.setNumThreads(1)
p=Path(__file__).resolve().parent;J=p/'journey-expansion-1493';O=J/'signal-street-sky-candidate-1660';O.mkdir(exist_ok=True)
D=J/'west-full-feature-refine-1559';A=np.load(D/'west-full-corrected-1559-private.npz');R=A['R'];cams=json.load(open(D/'camera-list-1559-private.json'));files={f.stem:f for d in (J/'original-panoramas-1497',J/'original-panoramas-1504')for f in d.glob('*.jpg')};M=J/'west-full-masks-1564'
H,W=192,384;Y,X=np.mgrid[:H,:W].astype('f4');az=(X+.5)/W*2*np.pi;el=(.5-(Y+.5)/H)*np.pi;ray=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)
def sample(i):
 q=ray@R[i];u=np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)/(2*np.pi);v=.5-np.arcsin(np.clip(q[...,1],-1,1))/np.pi
 im=cv2.imread(str(files[cams[i]['id']]),cv2.IMREAD_REDUCED_COLOR_4)[...,::-1];l=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0)
 def rem(im,mode):return cv2.remap(im,(u*im.shape[1]-.5).astype('f4'),(v*im.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
 valid=(cv2.erode((rem(l,cv2.INTER_NEAREST)==10).astype('u1'),np.ones((3,3),'u1'))>0)&(el>.03)
 return rem(im,cv2.INTER_LINEAR).astype('f4')/255.,valid
train=[58,60,61,63,64,65,66,67,69,70,72,74,76,78,80];reserve=[62,68];a=[];m=[]
for i in train:
 c,valid=sample(i);a.append(c);m.append(valid)
a=np.array(a);m=np.array(m);V=np.where(m[...,None],a,np.nan);median=np.nanmedian(V,axis=0);dev=np.nanmedian(abs(V-median[None]),axis=(0,3));cnt=m.sum(0);good=(cnt>=3)&(dev<.115)&np.isfinite(median).all(-1)
# Smooth direction basis fit across eligible actual sky rays only.
x,y,z=ray.transpose(2,0,1);basis=np.stack([np.ones_like(x),x,y,z,x*y,x*z,y*z,x*x-z*z,y*y,x*y*y,z*y*y],-1)
beta=np.linalg.lstsq(basis[good],median[good],rcond=None)[0];fit=np.clip(basis@beta,.03,1)
w=good.astype('f4')*np.minimum(cnt,10);corr=np.where(good[...,None],median-fit,0);num=gaussian_filter(corr*w[...,None],(1.,2.,0),mode=('nearest','wrap','nearest'));den=gaussian_filter(w,(1.,2.),mode=('nearest','wrap'));result=np.clip(fit+num/np.maximum(den[...,None],1e-6)*np.clip(den/2,0,1)[...,None],0,1)
# Horizon fill for lower hemisphere is a neutral extrapolation of sky
# only; it never includes real city imagery or the photographed ground.
result[el<0]=np.broadcast_to(result[H//2-1: H//2],result.shape)[el<0]*.65
# Old compact cell flat world background color, compared only to sky-ray fit.
rows=[]
for i in reserve:
 c,v=sample(i);v&=el>.04;err=lambda q:float(np.mean(abs(q[v]-c[v])))
 # Standard display sRGB conversion of prior linear flat vector.
 base=np.where(np.array([.48,.58,.76])*.4<=.0031308,np.array([.48,.58,.76])*.4*12.92,1.055*(np.array([.48,.58,.76])*.4)**(1/2.4)-.055)
 rows.append({'cameraIndex':i,'eligibleSkyDirections':int(v.sum()),'previousFlatRGBMAE':err(np.broadcast_to(base,c.shape)),'newDirectionSkyRGBMAE':err(result)})
Image.fromarray(np.uint8(result*255)).resize((768,384),Image.Resampling.BICUBIC).save(O/'near-dusk-sky-candidate-private.png')
sky={'trainingCameras':train,'reservedSkyFitCameras':reserve,'actualSupportedSkyDirections':int(good.sum()),'totalUpperHemisphereDirections':int((el>.03).sum()),'checks':rows,'limits':'Sky-only captured directional appearance and smooth polynomial fill, not calibrated physical radiance or exact weather; reserve cameras excluded from sky fit, not globally withheld.'}
(O/'near-dusk-sky-public.json').write_text(json.dumps(sky,indent=2));print('sky',sky,flush=True)
# Read the actual named primary carriageways and source OSM lane tags.
E=J/'elevated-city-1506';G=json.load(open(J/'journey-map-plan-1493-public.json'))['originWGS84'];root=ET.parse(J/'map/journey-corridor.osm').getroot();R0=pq.read_table(E/'segment-20261216.parquet',columns=['id','names','sources','class','subtype','geometry']).to_pylist();roads=[]
for r in R0:
 if r['subtype']!='road' or r['class']!='primary' or not r.get('names') or r['names'].get('primary')!='中山东二路':continue
 b=r['geometry'];e='<'if b[0]==1 else '>';ty,n=struct.unpack_from(e+'II',b,1)
 if ty!=2:continue
 q=np.frombuffer(b,offset=9,count=n*2,dtype=e+'f8').reshape(-1,2);P=np.c_[(q[:,0]-G['lon'])*G['metersPerDegLon'],(G['lat']-q[:,1])*G['metersPerDegLat']]
 if P[:,0].max()<40 or P[:,0].min()>280 or P[:,1].max()<400 or P[:,1].min()>660:continue
 wid=r['sources'][0]['record_id'].split('@')[0][1:];w=root.find(f"way[@id='{wid}']");t={x.get('k'):x.get('v')for x in w.findall('tag')}if w is not None else {}
 if t.get('lanes')!='3' or t.get('oneway')!='yes':continue
 roads.append({'overtureSegmentID':r['id'],'osmWay':wid,'actualMappedCenterlineXZ':P.tolist(),'osmLanes':3,'osmOneWay':True,'mapName':'East Zhongshan No. 2 Road'})
rep={'roads':roads,'inferredLaneWidthM':3.25,'limits':'Actual mapped road centerlines and OSM one-way/three-lane tags. Width, paint, traffic and positions are illustrative; actual geometry support check required before render.'}
(O/'street-lane-map-public.json').write_text(json.dumps(rep,indent=2));print('roads',len(roads),[q['osmWay']for q in roads],flush=True)
