"""Frozen ViLT answers for matched original/gray image inputs on a CUDA GPU."""
from pathlib import Path
import os,json,time,random,hashlib,platform,importlib.metadata as md
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch
from PIL import Image
from transformers import ViltProcessor,ViltForQuestionAnswering
ROOT=Path(os.environ.get('VISIONAI_ROOT','/content/visionai_week13'));D=ROOT/'data';R=ROOT/'results';R.mkdir(exist_ok=True)
MODEL='dandelin/vilt-b32-finetuned-vqa';REV='d0a1f6ab88522427a7ae76ceb6e1e1e7b68a1d08';SEED=42
assert torch.cuda.is_available(),'CUDA GPU required'
torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
def seed():random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
def write(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
seed();manifest=json.loads((D/'manifest.json').read_text());questions=manifest['questions']
image_meta={r['image_id']:r for r in manifest['images']}
images={}
for i,r in image_meta.items():
 p=D/r['file_name'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
 images[i]=Image.open(p).convert('RGB')
processor=ViltProcessor.from_pretrained(MODEL,revision=REV,token=False)
model=ViltForQuestionAnswering.from_pretrained(MODEL,revision=REV,token=False,use_safetensors=False).to('cuda').eval().requires_grad_(False)
processor.save_pretrained(R/'processor');write(R/'model_config.json',model.config.to_dict())
protocol={'model':MODEL,'revision':REV,'seed':SEED,'batch_size':1,'precision':'float32','gradient_updates':0,
 'conditions':{'original':'Original RGB image','gray':'RGB (127,127,127) at exactly the original image dimensions; same processor, question and pixel mask'},
 'patch_control':'Reset Python, NumPy, CPU and CUDA seed 42 immediately before every forward, so the paired original/gray runs select identical image patch positions; max_image_length kept from checkpoint; original dimensions/pixel_mask retained.',
 'answer_rule':'argmax of 3129 answer logits; report sigmoid(logit) as an uncalibrated independent-label score, not a softmax probability',
 'main_question_ids':[r['question_id'] for r in questions if r['role']=='main'],
 'probe_question_ids':manifest['question_probe']['question_ids'],
 'ordering':'For each question run original then gray; each input uses batch size one. Probe extras excluded from aggregate metrics.',
 'scope':'Functional diagnostic, not verified held-out performance. No fine-tuning, no threshold or hyperparameter tuning on answers. Gray retains image geometry and is not a separately trained language-only baseline.'}
write(R/'protocol.json',protocol)
print('MODEL_READY',torch.cuda.get_device_name(0),sum(p.numel() for p in model.parameters()),flush=True)
with torch.inference_mode():
 warm=processor(images=images[questions[0]['image_id']],text=questions[0]['question'],return_tensors='pt').to('cuda')
 seed();model(**warm)
torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
rows=[];all_logits={'original':[],'gray':[]};seconds={'original':0.,'gray':0.};mask_checks=0
with torch.inference_mode():
 for k,q in enumerate(questions):
  original=images[q['image_id']];blank=Image.new('RGB',original.size,(127,127,127))
  enc={c:processor(images=im,text=q['question'],return_tensors='pt') for c,im in [('original',original),('gray',blank)]}
  assert all(torch.equal(enc['original'][key],enc['gray'][key]) for key in ['input_ids','attention_mask','token_type_ids','pixel_mask'])
  mask_checks+=1;record={'question_id':q['question_id'],'image_id':q['image_id'],'role':q['role'],'question':q['question'],'answer_type':q['answer_type'],'input_shape':list(enc['original']['pixel_values'].shape),'valid_pixels':int(enc['original']['pixel_mask'].sum())}
  for condition in ['original','gray']:
   seed();torch.cuda.synchronize();start=time.perf_counter()
   logits=model(**enc[condition].to('cuda')).logits[0].float().cpu()
   torch.cuda.synchronize();seconds[condition]+=time.perf_counter()-start
   arr=logits.numpy();all_logits[condition].append(arr)
   best=torch.topk(logits,5);idx=int(best.indices[0])
   record[condition]={'answer_id':idx,'answer':model.config.id2label[idx],'logit':float(logits[idx]),'sigmoid_score':float(torch.sigmoid(logits[idx])),
    'top5':[{'answer_id':int(i),'answer':model.config.id2label[int(i)],'logit':float(v),'sigmoid_score':float(torch.sigmoid(v))} for i,v in zip(best.indices,best.values)]}
  rows.append(record)
  if (k+1)%20==0:print('ANSWERED',k+1,'/',len(questions),flush=True)
np.savez_compressed(R/'logits.npz',question_ids=np.array([q['question_id'] for q in questions]),**{k:np.stack(v) for k,v in all_logits.items()})
write(R/'predictions.json',rows)
env={'gpu':torch.cuda.get_device_name(0),'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory,'cuda':torch.version.cuda,'python':platform.python_version(),
 'platform':platform.platform(),'packages':{p:md.version(p) for p in ['torch','torchvision','transformers','numpy','Pillow','huggingface_hub','matplotlib']},
 'precision':'float32','batch_size':1,'seed':SEED,'tf32':False,'deterministic_algorithms':True,'model_parameters':sum(p.numel() for p in model.parameters()),'n_answer_classes':model.config.num_labels,
 'pixel_mask_equality_checks':mask_checks,'timing_forward_transfer_sum_seconds':seconds,'timing_scope':'Sum of synchronized per-question input transfer, forward and logits copy; excludes preprocessing, image reads, warmup, model load/download and evaluation; original->gray order, single run.',
 'max_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'preprocessor':processor.image_processor.to_dict(),'checkpoint_max_image_length':model.config.max_image_length}
write(R/'environment.json',env);print('INFERENCE_DONE',json.dumps(env),flush=True)
