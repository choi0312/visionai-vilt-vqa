"""Run the official VQA evaluator and summarize fixed paired image interventions."""
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
from copy import deepcopy
from collections import Counter
import os,json,io
from third_party.official_vqa_eval import VQAEval
ROOT=Path(os.environ.get('VISIONAI_ROOT',str(Path(__file__).resolve().parents[1])));R=ROOT/'results'
manifest=json.loads((ROOT/'data/manifest.json').read_text());preds=json.loads((R/'predictions.json').read_text())
meta={r['question_id']:r for r in manifest['questions']};byid={r['question_id']:r for r in preds}
ids=[r['question_id'] for r in manifest['questions'] if r['role']=='main'];assert len(ids)==120
def write(name,o):(R/name).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
summary={};all_records={};official={};evidence={}
for condition in ['original','gray']:
 g=SimpleNamespace(qa={i:deepcopy(meta[i]) for i in ids},getQuesIds=lambda:ids)
 p=SimpleNamespace(qa={i:{'question_id':i,'answer':byid[i][condition]['answer']} for i in ids})
 evaluator=VQAEval(g,p,n=8)
 with redirect_stdout(io.StringIO()):evaluator.evaluate(ids)
 rows=[];ev={}
 for i in ids:
  clean=lambda s:s.replace('\n',' ').replace('\t',' ').strip()
  refs=[clean(a['answer']) for a in meta[i]['answers']];answer=clean(byid[i][condition]['answer'])
  # Match the official implementation, including its conditional normalization.
  if len(set(refs))>1:
   refs=[evaluator.processDigitArticle(evaluator.processPunctuation(s)) for s in refs]
   answer=evaluator.processDigitArticle(evaluator.processPunctuation(answer))
  matches=refs.count(answer)
  score=sum(min(1.,(matches-int(ref==answer))/3.) for ref in refs)/10.
  assert abs(score-evaluator.evalQA[i]/100.)<1e-9
  ev[str(i)]={'references':refs,'prediction':answer,'matches':matches}
  rows.append({'question_id':i,'image_id':meta[i]['image_id'],'answer_type':meta[i]['answer_type'],'answer':byid[i][condition]['answer'],'normalized_answer':answer,'vqa_score':score,'matches':matches})
 rmap={r['question_id']:r for r in rows}
 pairs=[]
 for pair in manifest['pairs']:
  a,b=pair['question_ids'];x,y=rmap[a],rmap[b]
  pairs.append({'pair_id':pair['pair_id'],'answer_type':pair['answer_type'],'question_ids':[a,b],
   'answers_differ':x['normalized_answer']!=y['normalized_answer'],'both_full_score':x['vqa_score']>1-1e-9 and y['vqa_score']>1-1e-9,'mean_score':(x['vqa_score']+y['vqa_score'])/2})
 bytype={kind:{'n_questions':sum(r['answer_type']==kind for r in rows),'vqa_score_percent':100*sum(r['vqa_score'] for r in rows if r['answer_type']==kind)/sum(r['answer_type']==kind for r in rows)} for kind in ['yes/no','number','other']}
 summary[condition]={'n_questions':120,'n_pairs':60,'vqa_score_percent':100*sum(r['vqa_score'] for r in rows)/120,
  'per_answer_type':bytype,'pair_answer_change_count':sum(r['answers_differ'] for r in pairs),'pair_answer_change_percent':100*sum(r['answers_differ'] for r in pairs)/60,
  'both_full_score_pair_count':sum(r['both_full_score'] for r in pairs),'both_full_score_pair_percent':100*sum(r['both_full_score'] for r in pairs)/60}
 all_records[condition]={'questions':rows,'pairs':pairs};official[condition]={'accuracy':evaluator.accuracy,'evalQA':evaluator.evalQA};evidence[condition]=ev
orig={r['question_id']:r for r in all_records['original']['questions']};gray={r['question_id']:r for r in all_records['gray']['questions']}
comparison={'answer_changed_count':sum(orig[i]['normalized_answer']!=gray[i]['normalized_answer'] for i in ids),
 'original_higher_score':sum(orig[i]['vqa_score']>gray[i]['vqa_score']+1e-9 for i in ids),
 'gray_higher_score':sum(orig[i]['vqa_score']+1e-9<gray[i]['vqa_score'] for i in ids),
 'equal_score':sum(abs(orig[i]['vqa_score']-gray[i]['vqa_score'])<1e-9 for i in ids)}
metrics={'conditions':summary,'paired_original_gray':comparison,'evaluation':{'reference_answers_per_question':10,'method':'Official VQA leave-one-annotator-out mean of min(match_count_among_other_9/3,1); original evaluator conditional punctuation/digit/article normalization preserved.',
 'unit':'percent; question-level average, with exactly 40 questions per answer type','n_main_questions':120,'n_pairs':60,'n_unique_images':120,'extra_probe_questions_excluded':2,
 'limits':'Checkpoint diagnostic, not verified held-out evaluation. ViLT authors train on most validation images. Gray images preserve geometry and may be out of distribution; not a separately trained language-only model.'}}
write('metrics.json',metrics);write('per_question_metrics.json',all_records);write('official_evaluation.json',official);write('normalized_evidence.json',evidence)
print('EVALUATION_DONE',json.dumps(metrics),flush=True)
