"""Plot real VQA pairs, original/gray score comparisons and question changes."""
from pathlib import Path
import os,json,textwrap,platform,importlib.metadata as md
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(os.environ.get('VISIONAI_ROOT',str(Path(__file__).resolve().parents[1])));R=ROOT/'results';F=ROOT/'figures';F.mkdir(exist_ok=True)
m=json.loads((ROOT/'data/manifest.json').read_text());s=json.loads((R/'metrics.json').read_text());per=json.loads((R/'per_question_metrics.json').read_text())
meta={r['question_id']:r for r in m['questions']};imeta={r['image_id']:r for r in m['images']};pred={r['question_id']:r for r in json.loads((R/'predictions.json').read_text())}
scores={c:{r['question_id']:r['vqa_score'] for r in per[c]['questions']} for c in ['original','gray']}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200})
def wrap(t,n=50):return '\n'.join(textwrap.wrap(t,n))
def img(i):return Image.open(ROOT/'data'/imeta[i]['file_name']).convert('RGB')
def save(fig,name):fig.savefig(F/name,bbox_inches='tight',pad_inches=.08);plt.close(fig)
success=next(x['pair_id'] for x,y in zip(per['original']['pairs'],per['gray']['pairs']) if x['both_full_score'] and not y['both_full_score'])
failure=next(x['pair_id'] for x in per['original']['pairs'] if x['answer_type']=='number' and not x['both_full_score'] and not x['answers_differ'])
pair_ids=[success,failure]
for pid,name in zip(pair_ids,['paired_examples.png','counting_failure.png']):
 fig,axs=plt.subplots(1,2,figsize=(10,3.5))
 pair=m['pairs'][pid]
 for col,qid in enumerate(pair['question_ids']):
  q=meta[qid];p=pred[qid];ax=axs[col]
  ax.imshow(img(q['image_id']));ax.set_xticks([]);ax.set_yticks([])
  ax.set_title(wrap(q['question'],52),fontsize=10)
  lines=[f'COCO {q["image_id"]} | Ref (mode): {q["multiple_choice_answer"]}',
   f'Original: {p["original"]["answer"]} | VQA {100*scores["original"][qid]:.0f}',
   f'Gray: {p["gray"]["answer"]} | VQA {100*scores["gray"][qid]:.0f}']
  ax.set_xlabel('\n'.join(wrap(t,59) for t in lines),fontsize=10)
 fig.tight_layout(w_pad=.9);save(fig,name)
fig,axs=plt.subplots(1,2,figsize=(10,2.65),gridspec_kw={'width_ratios':[1.35,1]})
colors=['#337da5','#d08232'];labels=['Original','Gray'];pos=[0,1,2,3];width=.36
for j,c in enumerate(['original','gray']):
 d=s['conditions'][c];values=[d['vqa_score_percent']]+[d['per_answer_type'][t]['vqa_score_percent'] for t in ['yes/no','number','other']]
 bars=axs[0].bar([x+(j-.5)*width for x in pos],values,width,color=colors[j],label=labels[j])
 for b,v in zip(bars,values):axs[0].text(b.get_x()+b.get_width()/2,v+1,f'{v:.1f}',fontsize=8,ha='center')
axs[0].set_xticks(pos,['All (120)','Yes/no (40)','Number (40)','Other (40)']);axs[0].set_title('Soft VQA score (%)')
for j,c in enumerate(['original','gray']):
 d=s['conditions'][c];values=[d['pair_answer_change_percent'],d['both_full_score_pair_percent']]
 bars=axs[1].bar([x+(j-.5)*width for x in [0,1]],values,width,color=colors[j])
 for b,v in zip(bars,values):axs[1].text(b.get_x()+b.get_width()/2,v+1,f'{v:.1f}',fontsize=8,ha='center')
axs[1].set_xticks([0,1],['Different answers','Both full score']);axs[1].set_title('Complementary pair checks (%; n=60)')
for ax in axs:ax.set_ylim(0,108);ax.set_yticks([0,25,50,75,100]);ax.tick_params(labelsize=8)
fig.legend(*axs[0].get_legend_handles_labels(),frameon=False,fontsize=9,ncols=2,loc='upper center',bbox_to_anchor=(.5,1.1))
fig.tight_layout(w_pad=1.0);save(fig,'condition_comparison.png')
probe=m['question_probe'];fig,axs=plt.subplots(1,2,figsize=(10,3.4),gridspec_kw={'width_ratios':[1,1.5]})
axs[0].imshow(img(probe['image_id']));axs[0].set_title(f'Same image: COCO {probe["image_id"]}',fontsize=10);axs[0].set_xticks([]);axs[0].set_yticks([])
axs[1].axis('off')
for k,qid in enumerate(probe['question_ids']):
 q=meta[qid];p=pred[qid];y=.98-k*.34
 axs[1].text(0,y,wrap(q['question'],57),fontsize=10,weight='bold',va='top')
 axs[1].text(0,y-.12,wrap(f'Original: {p["original"]["answer"]} | Gray: {p["gray"]["answer"]}',62),fontsize=10,va='top')
 axs[1].text(0,y-.21,wrap('Ref (mode): '+q['multiple_choice_answer'],62),fontsize=9,color='#555555',va='top')
fig.tight_layout(w_pad=1);save(fig,'question_variation.png')
selection={'paired_examples':{'pair_ids':pair_ids,'rule':'Post-hoc explanation: first original-both-full/gray-not-both-full pair; first number pair with same original answer and not both full score. Selected to show success and failure, not a representative random subsample.'},
 'question_variation':probe,'figure_image_ids':sorted({i for pid in pair_ids for i in m['pairs'][pid]['image_ids']}|{probe['image_id']})}
(R/'selected_examples.json').write_text(json.dumps(selection,ensure_ascii=False,indent=2)+'\n')
(R/'plot_environment.json').write_text(json.dumps({'python':platform.python_version(),'packages':{p:md.version(p) for p in ['matplotlib','numpy','Pillow']},'scope':'Figures rendered locally from downloaded Colab prediction outputs; no additional model inference.'},indent=2)+'\n')
print('PLOTS_DONE',json.dumps(selection),flush=True)
