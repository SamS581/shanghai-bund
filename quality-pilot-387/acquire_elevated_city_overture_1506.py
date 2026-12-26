"""Source Overture 2026-12-16.0 via official STAC candidate file index.
Use HTTPS read-only ranged Parquet access rather than unavailable
Arrow S3 DNS. Filter bounding-box intersecting rows, preserve original
geospatial WKB and relevant tags/source fields. ODbL attribution.
No citywide full-file crawl or height fabrication.
"""
import json,os,hashlib,concurrent.futures
from pathlib import Path
import pyarrow as pa,pyarrow.parquet as pq,pyarrow.compute as pc
import fsspec
from overturemaps.core import _get_files_from_stac
from overturemaps.models import BBox
p=Path('quality-pilot-387/journey-expansion-1493/elevated-city-1506');p.mkdir(exist_ok=True);release='2026-12-16.0'
configs=[('building','buildings',(121.42,31.18,121.57,31.30),['id','names','sources','height','min_height','num_floors','is_underground','class','subtype','facade_color','roof_color','roof_shape','geometry','bbox','has_parts']),('water','base',(121.42,31.18,121.57,31.30),['id','names','sources','class','subtype','geometry','bbox']),('land_use','base',(121.47,31.225,121.52,31.25),['id','names','sources','class','subtype','geometry','bbox']),('segment','transportation',(121.47,31.225,121.52,31.25),['id','names','sources','class','subtype','geometry','bbox','surface','road'])]
def query(config):
 typ,theme,bbox,desired=config;paths=_get_files_from_stac(theme,typ,BBox(*bbox),release);assert paths is not None and len(paths)>0
 xmin,ymin,xmax,ymax=bbox;tabs=[];stats=[];fs=fsspec.filesystem('https',client_kwargs={'trust_env':True},block_size=1024*1024)
 for path in paths:
  _,key=path.split('/',1);u='https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/'+key
  with fs.open(u,'rb',block_size=1024*1024,cache_type='readahead')as f:
   pf=pq.ParquetFile(f);schema=pf.schema_arrow;cols=[c for c in desired if c in schema.names]; assert 'geometry'in cols and 'bbox'in cols
   ix={pf.metadata.row_group(0).column(i).path_in_schema:i for i in range(pf.metadata.num_columns)}
   use=[]
   for i in range(pf.num_row_groups):
    g=pf.metadata.row_group(i)
    def st(k):
     j=ix.get('bbox.'+k);return g.column(j).statistics if j is not None else None
    a,b,c,e=st('xmin'),st('xmax'),st('ymin'),st('ymax')
    if not all(q is not None and q.has_min_max for q in (a,b,c,e))or (a.min<xmax and b.max>xmin and c.min<ymax and e.max>ymin):use.append(i)
   print(typ,'rowgroups',len(use),'/',pf.num_row_groups,flush=True)
   for i in use:
    t=pf.read_row_group(i,columns=cols,use_threads=False)
    bb=t['bbox'];m=pc.and_kleene(pc.and_kleene(pc.less(pc.struct_field(bb,'xmin'),xmax),pc.greater(pc.struct_field(bb,'xmax'),xmin)),pc.and_kleene(pc.less(pc.struct_field(bb,'ymin'),ymax),pc.greater(pc.struct_field(bb,'ymax'),ymin)));t=t.filter(pc.fill_null(m,False));tabs.append(t);print(typ,'rowgroup',i,'kept',len(t),flush=True)
   stats.append({'path':key,'sourceRows':pf.metadata.num_rows,'sourceRowGroups':pf.num_row_groups,'intersectingRowGroups':len(use)})
 if not tabs:raise RuntimeError('No intersecting tables')
 t=pa.concat_tables(tabs,promote_options='default');f=p/f'{typ}-20261216.parquet';pq.write_table(t,f,compression='zstd');sha=hashlib.sha256(f.read_bytes()).hexdigest()
 rep={'type':typ,'release':release,'bboxWGS84':bbox,'rows':len(t),'columns':t.column_names,'files':stats,'bytes':f.stat().st_size,'sha256':sha,'license':'ODbL 1.0 / © Overture Maps Foundation and contributors','limits':'Original mapped feature geometry clipped by bounding-box predicate, not new survey or exact building height. Preserve source attributes and verify landmark models separately.'};(p/f'{typ}-1506-public.json').write_text(json.dumps(rep,indent=2));print('COMPLETE',typ,len(t),f.stat().st_size,flush=True);return rep
with concurrent.futures.ThreadPoolExecutor(max_workers=2)as ex:
 for c in ex.map(query,configs):print('VERIFIED',c['type'],c['sha256'],flush=True)
