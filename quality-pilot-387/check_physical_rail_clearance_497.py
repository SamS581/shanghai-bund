"""Inspect actual rail cap geometry against established corridor centerline.
Reports horizontal separation only, not collision-ready game navigation."""
import bpy,numpy as np,json,sys
from pathlib import Path
m=json.load(open('release382/Full-scene/scene-manifest.json'));route=np.array(m['splat']['routePointsM']);route=route[np.argsort(route[:,2])];o=bpy.data.objects['solid continuous rail cap'];a=np.array([o.matrix_world@v.co for v in o.data.vertices]);z=-a[:,1];x=np.interp(z,route[:,2],route[:,0]);distance=a[:,0]-x
sel=(z>=route[:,2].min())&(z<=route[:,2].max());r={'variant':sys.argv[sys.argv.index('--')+1],'capVertices':int(sel.sum()),'minimumHorizontalXM':float(distance[sel].min()),'p05HorizontalXM':float(np.percentile(distance[sel],5)),'below3p2M':int(np.sum(distance[sel]<3.2)),'minimumZ':float(z[sel][np.argmin(distance[sel])]),'limits':'Horizontal X separation relative to centerline; not actual navigation/collision, lateral normal differs for curved shore.'}
p=Path('quality-pilot-387/rail-bay-497-actual');(p/('clearance-'+r['variant']+'.json')).write_text(json.dumps(r,indent=2));print(r)
