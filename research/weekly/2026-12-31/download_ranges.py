import concurrent.futures, hashlib,json,subprocess, pathlib
m=json.load(open('catalog-manifest.json')); n=m['base']['bytes']; step=2**20
url='https://snapshot.junmeng.work'+m['base']['url']; dest=pathlib.Path('snapshot/anime/base')/str(m['baseVersion']); tmp=pathlib.Path('chunks');tmp.mkdir(exist_ok=True)
def get(i):
 a=i*step;b=min(n,a+step)-1;p=tmp/str(i);h=tmp/(str(i)+'.headers')
 for trial in range(3):
  r=subprocess.run(['curl','-fLsS','--max-time','25','-H',f'Range: bytes={a}-{b}','-D',str(h),url,'-o',str(p)],capture_output=True)
  if r.returncode==0 and p.stat().st_size==b-a+1 and f'content-range: bytes {a}-{b}/{n}' in h.read_text().lower():
   return i
 raise RuntimeError((i,r.stderr.decode()[:150]))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as p:
 for i in p.map(get,range((n+step-1)//step)):print(i,flush=True)
with dest.open('wb') as out:
 for i in range((n+step-1)//step):out.write((tmp/str(i)).read_bytes())
sha=hashlib.sha256(dest.read_bytes()).hexdigest();print('SHA',sha,flush=True);assert sha==m['base']['sha256']
