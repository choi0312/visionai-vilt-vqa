"""Independently check saved logits, soft-VQA arithmetic, paired sampling and hashes."""
from pathlib import Path
from collections import Counter
import os,json,hashlib,math
import numpy as np
ROOT=Path(os.environ.get('VISIONAI_ROOT',str(Path(__file__).resolve().parents[1])));R=ROOT/'results'
m=json.loads((ROOT/'data/manifest.json').read_text());p=json.loads((R/'predictions.json').read_text());e=json.loads((R/'normalized_evidence.json').read_text());s=json.loads((R/'metrics.json').read_text())
v=np.load(R/'logits.npz');cfg=json.loads((R/'model_config.json').read_text());env=json.loads((R/'environment.json').read_text())
assert len(m['pairs'])==60 and len({i for pair in m['pairs'] for i in pair['image_ids']})==120
assert Counter(pair['answer_type'] for pair in m['pairs'])=={'yes/no':20,'number':20,'other':20}
meta={q['question_id']:q for q in m['questions']};ids=[q['question_id'] for q in m['questions'] if q['role']=='main']
assert len(p)==122 and [r['question_id'] for r in p]==v['question_ids'].tolist()
assert env['pixel_mask_equality_checks']==122
assert json.loads((R/'protocol.json').read_text())['gradient_updates']==0
score={};checks=[]
for c in ['original','gray']:
 assert v[c].shape==(122,3129) and np.isfinite(v[c]).all()
 for k,r in enumerate(p):
  a=int(v[c][k].argmax());assert a==r[c]['answer_id'] and cfg['id2label'][str(a)]==r[c]['answer']
  assert abs(float(v[c][k,a])-r[c]['logit'])<1e-7
  assert abs(1/(1+math.exp(-r[c]['logit']))-r[c]['sigmoid_score'])<1e-7
 scores={}
 for i in ids:
  z=e[c][str(i)];k=sum(a==z['prediction'] for a in z['references']);assert len(z['references'])==10
  # Closed form is independent of the official evaluator's leave-one-out loops.
  scores[i]=(k*min(max(k-1,0)/3,1)+(10-k)*min(k/3,1))/10
 mean=100*sum(scores.values())/120;assert abs(mean-s['conditions'][c]['vqa_score_percent'])<1e-10
 for typ in ['yes/no','number','other']:
  members=[i for i in ids if meta[i]['answer_type']==typ]
  assert len(members)==40
  assert abs(100*sum(scores[i] for i in members)/40-s['conditions'][c]['per_answer_type'][typ]['vqa_score_percent'])<1e-10
 both=sum(all(scores[i]>1-1e-9 for i in pair['question_ids']) for pair in m['pairs'])
 change=sum(e[c][str(a)]['prediction']!=e[c][str(b)]['prediction'] for a,b in [pair['question_ids'] for pair in m['pairs']])
 assert both==s['conditions'][c]['both_full_score_pair_count'] and change==s['conditions'][c]['pair_answer_change_count']
 score[c]=mean
for pair in m['pairs']:
 a,b=pair['question_ids'];assert meta[a]['question']==meta[b]['question'] and meta[a]['multiple_choice_answer']!=meta[b]['multiple_choice_answer']
report={'status':'passed','independent_vqa_score_percent':score,'checks':['120 unique images in 60 nonoverlapping complementary pairs','20 pairs per answer type','122 original/gray predictions reconstructed from full 3129-class logits','sigmoid is a separate-label score, not a softmax probability','10-reference soft VQA score via independent closed form','40 questions per answer type','pair answer-change and both-full-score counts','2 probe extras excluded'],
 'sha256':{f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in ['logits.npz','predictions.json','normalized_evidence.json','metrics.json']}}
(R/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
