"""Check dated public records and the Git blob containing the historical ranking equation."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import urllib.request as http

OUT=Path(__file__).resolve().parents[2]/'outputs/raacs-validation-2026-12-01/public-priority-v2'
REPO='Reimangod/raacs-study'
API='https://api.github.com/repos/'+REPO
COMMIT='2da826a6bf7f55185fa533b6ec17a9ff0e820cef'

def get(url):
    req=http.Request(url, headers={'User-Agent':'public-scientific-record-verification'})
    with http.urlopen(req,timeout=45) as resp:
        return resp.read()

def slim(e):
    payload=e.get('payload') or {}
    return dict(id=e['id'],type=e['type'],time=e['created_at'],public=e['public'],repo=e['repo']['name'],
                payload={k:payload.get(k) for k in ('head','before','ref','ref_type') if k in payload})

def archive(hour):
    url=f'https://data.gharchive.org/{hour}.json.gz'
    raw=get(url)
    hits=[]
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as file:
        for line in file:
            if REPO.lower().encode() in line.lower():
                x=json.loads(line)
                if x['repo']['name'].lower()==REPO.lower():
                    hits.append(slim(x))
    return dict(url=url,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),matching_events=hits)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    timeline=API+'/events?per_page=100'
    events=[slim(x) for x in json.loads(get(timeline))]
    assert any(q['type']=='PublicEvent' and q['public'] for q in events)
    linked=next(x for x in events if x['public'] and x['payload'].get('head')==COMMIT)
    tree=json.loads(get(API+'/git/trees/'+COMMIT+'?recursive=1'))
    contents={}
    for name in ['historical/frontierloop/beam.py','historical/benchmark/local_sampler_primitives.py']:
        entry=next(x for x in tree['tree'] if x['path']==name)
        url='https://raw.githubusercontent.com/'+REPO+'/'+COMMIT+'/'+name
        blob=get(url)
        actual=hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()
        assert actual==entry['sha']
        lines=blob.decode().splitlines()
        matches=[i for i,t in enumerate(lines,1) if any(k in t for k in ('def activation_fraction','residual_priority\']*activation/cost','def select_bank','en_energy_importance','residual_priority\']+=','residual_priority\'] +='))]
        assert matches
        contents[name]=dict(url=url,html=f'https://github.com/{REPO}/blob/{COMMIT}/{name}',git_blob=actual,sha256=hashlib.sha256(blob).hexdigest(),lines_of_interest=matches)
    with ThreadPoolExecutor(max_workers=3) as pool:
        archived=list(pool.map(archive,('2026-10-31-12','2026-10-31-13','2026-11-01-2')))
    data=dict(checked_utc=datetime.now(timezone.utc).isoformat(),timeline=timeline,
              repo_events=sorted(events,key=lambda e:e['time']),public_push_with_code=linked,blobs=contents,independent_archives=archived,
              qre_arxiv_v1_utc='2026-11-09T16:39:58Z',qre_record='https://arxiv.org/abs/2611.12672',
              interpretation='Dated public push is evidence that this RAACS implementation was available by its timestamp. It does not establish originality across the complete literature, first invention, or knowledge of other authors.')
    (OUT/'records.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print([(a['url'],len(a['matching_events'])) for a in archived]);print(contents)
if __name__=='__main__':
    main()
