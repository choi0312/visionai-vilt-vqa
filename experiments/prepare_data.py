"""Select disjoint, CC BY 2.0 complementary VQAv2 validation image pairs."""
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os,json,random,hashlib,urllib.request,time
ROOT=Path(os.environ.get('VISIONAI_ROOT',str(Path(__file__).resolve().parents[1])))
D=ROOT/'data';C=ROOT/'source_cache';D.mkdir(exist_ok=True);C.mkdir(exist_ok=True)
URLS={
 'annotations':'https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip',
 'questions':'https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip',
 'pairs':'https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Complementary_Pairs_Val_mscoco.zip',
 'coco':'https://raw.githubusercontent.com/tylin/coco-caption/master/annotations/captions_val2014.json'}
def get(name,url):
 p=C/(name+('.json' if name=='coco' else '.zip'))
 if not p.exists():p.write_bytes(urllib.request.urlopen(url,timeout=120).read())
 if name=='coco':obj=json.loads(p.read_bytes())
 else:
  with ZipFile(p) as z:obj=json.loads(z.read(z.namelist()[0]))
 return obj,hashlib.sha256(p.read_bytes()).hexdigest()
sources={};hashes={}
for k,u in URLS.items():sources[k],hashes[k]=get(k,u)
qs={q['question_id']:q for q in sources['questions']['questions']}
ann={q['question_id']:q for q in sources['annotations']['annotations']}
meta={r['id']:r for r in sources['coco']['images']}
candidates=defaultdict(list);seen=set()
for a,b in sources['pairs']:
 a,b=sorted((a,b))
 if (a,b) in seen:continue
 seen.add((a,b));x,y=ann[a],ann[b];i,j=x['image_id'],y['image_id']
 if i==j or i not in meta or j not in meta:continue
 if meta[i]['license']!=4 or meta[j]['license']!=4:continue
 if qs[a]['question']!=qs[b]['question']:continue
 if x['answer_type']!=y['answer_type'] or len(x['answers'])!=10 or len(y['answers'])!=10:continue
 if x['multiple_choice_answer'].lower().strip()==y['multiple_choice_answer'].lower().strip():continue
 candidates[x['answer_type']].append((a,b))
rng=random.Random(42);selected=[];used=set()
for kind in ['yes/no','number','other']:
 options=sorted(candidates[kind]);rng.shuffle(options);picked=0
 for a,b in options:
  i,j=ann[a]['image_id'],ann[b]['image_id']
  if i in used or j in used:continue
  selected.append({'pair_id':len(selected),'answer_type':kind,'question_ids':[a,b],'image_ids':[i,j]})
  used.update([i,j]);picked+=1
  if picked==20:break
 assert picked==20,(kind,picked)
main_ids=[q for p in selected for q in p['question_ids']]
probe_image=selected[0]['image_ids'][0];base=selected[0]['question_ids'][0]
options=sorted(q for q in qs if qs[q]['image_id']==probe_image and q!=base)
options.sort(key=lambda q:(ann[q]['answer_type']==ann[base]['answer_type'],q))
extras=options[:2];assert len(extras)==2
records=[]
for qid in main_ids+extras:
 a=ann[qid];records.append({'question_id':qid,'image_id':a['image_id'],'question':qs[qid]['question'],'answer_type':a['answer_type'],'question_type':a['question_type'],'multiple_choice_answer':a['multiple_choice_answer'],'answers':a['answers'],'role':'main' if qid in main_ids else 'question_probe'})
images=[]
for i in sorted(used):
 r=meta[i];images.append({'image_id':i,'file_name':r['file_name'],'url':'https://s3.amazonaws.com/images.cocodataset.org/val2014/'+r['file_name'],'flickr_url':r['url'],'width':r['width'],'height':r['height'],'license':{'id':4,'name':'CC BY 2.0','url':'https://creativecommons.org/licenses/by/2.0/'}})
def fetch(r):
 p=D/r['file_name']
 if not p.exists():
  for k in range(4):
   try:p.write_bytes(urllib.request.urlopen(r['url'],timeout=45).read());break
   except Exception:
    if k==3:raise
    time.sleep(k+1)
 r['sha256']=hashlib.sha256(p.read_bytes()).hexdigest();r['bytes']=p.stat().st_size
 return r
with ThreadPoolExecutor(max_workers=8) as pool:images=list(pool.map(fetch,images))
manifest={'dataset':'VQAv2 val2014 complementary pairs, functional diagnostic subset','seed':42,
 'selection':'Sort/deduplicate official complementary question-ID pairs; require identical question, distinct majority answers, same answer type, 10 annotators each, both images CC BY 2.0. Shuffle each type in yes/no, number, other order using one random.Random(42); greedily take 20 pairs/type without reusing an image across any selected pair.',
 'candidate_pairs_by_type':{k:len(v) for k,v in candidates.items()},'n_pairs':60,'n_main_questions':120,'n_images':len(images),'n_probe_questions':len(extras),
 'question_probe':{'image_id':probe_image,'question_ids':[base]+extras,'rule':'First selected image; base paired question plus first two remaining official questions, prioritizing different answer type, then question ID; chosen before inference; probe extras excluded from quantitative metrics.'},
 'pairs':selected,'questions':records,'images':images,'sources':URLS,'source_sha256':hashes,
 'annotation_license':sources['annotations']['license'],'limits':'Not a verified held-out evaluation. ViLT author training code includes most validation images; membership for this HF checkpoint is undocumented. Unknown pretraining overlap. License- and answer-type-restricted paired sample, not full VQAv2.'}
(D/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print('DATA_READY',json.dumps({k:manifest[k] for k in ['candidate_pairs_by_type','n_pairs','n_main_questions','n_images','question_probe']}),sum(r['bytes'] for r in images),flush=True)
