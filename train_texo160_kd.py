"""Frozen UniMERNet Base teacher, fresh TEXO student, paired-image token KL."""
import os,sys
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('HF_DATASETS_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1');os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE','1')
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('MKL_NUM_THREADS','4')
from pathlib import Path
EXP=Path(os.environ.get('TEXO_EXPERIMENT', Path(__file__).resolve().parent))
import json,time,math,random,io,bisect,hashlib,copy,argparse,datetime,collections,gc,ctypes,threading,faulthandler
CFG=json.loads((EXP/'config.json').read_text())
sys.path.insert(0,CFG['source_frozen']);sys.path.insert(0,os.environ['UNIMERNET_ROOT'])
# Optional UniMERNet dependencies are pure Python; core torch/numpy/tokenizers
# resolve first from TEXO's Python 3.11 environment. No environment is upgraded.
sys.path.insert(0,str(EXP/'runtime_packages'))
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset,DataLoader,DistributedSampler,Sampler
import pyarrow as pa
import pyarrow.parquet as pq
import cv2
import transformers,transformers.utils
# UniMERNet uses this helper added in 4.42; exact eager/tracing semantics of the
# upstream helper, scoped to this process, retain TEXO's transformers 4.40.
if not hasattr(transformers.utils,'torch_int'):
 def torch_int(x):return x.to(torch.int64) if torch.jit.is_tracing() and isinstance(x,torch.Tensor) else int(x)
 transformers.utils.torch_int=torch_int
from transformers import PreTrainedTokenizerFast
from PIL import Image
from omegaconf import OmegaConf
os.environ.update(TEXO_ROOT=str(Path(CFG['test_index']).parent),
                  TEXO_DICT=CFG['dictionary'], TEXO_CACHE=CFG['cache'])
sys.path.insert(0,str(Path(__file__).resolve().parent))
from unimernet_parquet_adapter160_braces import install
install()
from unimernet.models.unimernet.unimernet import UniMERModel
from unimernet.processors.formula_processor import FormulaImageBaseProcessor
from texo.model.formulanet import FormulaNet
from texo.data.processor import TrainMERImageProcessor,EvalMERImageProcessor
from texo.utils.corpus_metrics import compute_metrics as _compute_metrics
def compute_metrics(records):return _compute_metrics(records,normalize=False)
from texo.utils.latex_normalization import normalize_latex

torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.set_num_threads(4);cv2.setNumThreads(1);pa.set_cpu_count(2);pa.set_io_thread_count(2)
TOKENIZER=PreTrainedTokenizerFast.from_pretrained(CFG['dictionary'],local_files_only=True)
assert len(TOKENIZER)==160 and (TOKENIZER.bos_token_id,TOKENIZER.pad_token_id,TOKENIZER.eos_token_id)==(0,1,2)
HEARTBEAT=[time.monotonic(),'initializing']
def heartbeat(phase):HEARTBEAT[:]=[time.monotonic(),phase]
def start_watchdog():
 def watch():
  while True:
   time.sleep(10)
   if time.monotonic()-HEARTBEAT[0]>300:
    print('STALL_ABORT',os.environ.get('RANK'),HEARTBEAT[1],flush=True)
    faulthandler.dump_traceback(all_threads=True);sys.stdout.flush();sys.stderr.flush();os._exit(74)
 threading.Thread(target=watch,name='training-liveness',daemon=True).start()

class PairedDataset(Dataset):
 def __init__(self,training):
  self.training=training;self.maps=[];self.tables=[];self.ends=[];self.sources=[]
  self.student_processor=TrainMERImageProcessor({'height':192,'width':672}) if training else EvalMERImageProcessor({'height':192,'width':672})
  self.teacher_base=FormulaImageBaseProcessor([192,672]) if training else None
  self.teacher_transform=EvalMERImageProcessor({'height':192,'width':672}).transform if training else None
  split='train' if training else 'eval';manifest=json.loads((Path(CFG['cache'])/'manifest.json').read_text());total=0
  root=Path(CFG['train_root'] if training else CFG['test_root'])
  refs={}
  if not training:
   for l in Path(CFG['test_index']).read_text().splitlines():
    r=json.loads(l);refs[r['parquet'],r['row_in_file']]=r
  for path in sorted(root.glob('*.parquet')):
   expected=manifest['sources'][split][path.name]
   assert expected['size']==path.stat().st_size and expected['mtime_ns']==path.stat().st_mtime_ns
   mmap=pa.memory_map(expected['image_cache'],'r');labelmap=pa.memory_map(expected['labels_cache'],'r');self.maps.extend([mmap,labelmap])
   image_table=pa.ipc.open_file(mmap).read_all();label_table=pa.ipc.open_file(labelmap).read_all()
   assert len(image_table)==expected['image_cache_rows'] and len(label_table)==expected['rows']
   pieces=[]
   for start,length in expected['image_ranges']:pieces.extend(image_table['image'].slice(start,length).chunks)
   images=pa.chunked_array(pieces,type=pa.binary());assert len(images)==len(label_table)
   table=pa.table({'image':images,'text':label_table['text']})
   self.tables.append(table);total+=len(table);self.ends.append(total)
   if not training:
    for i in range(len(table)):
     meta=refs[path.name,i];assert meta['text']==table['text'][i].as_py();self.sources.append(meta['dataset'])
  assert total==(CFG['train_count'] if training else CFG['test_count'])
  self.total=total
 def __len__(self):return self.total
 def __getitem__(self,index):
  number=bisect.bisect_right(self.ends,index);local=index-(self.ends[number-1] if number else 0);table=self.tables[number]
  raw=table['image'][local].as_py();raw=raw['bytes'] if isinstance(raw,dict) else raw
  with Image.open(io.BytesIO(raw)) as image:
   image=image.convert('RGB');student=self.student_processor(image)
   # Same source image and target prefix, each model's established geometry.
   # Teacher sees the clean image; student retains original train augmentation.
   teacher=self.teacher_transform(image=self.teacher_base.prepare_input(image))['image'][:1] if self.training else None
  return dict(pixel_values=student,teacher_pixel_values=teacher,text=table['text'][local].as_py(),id=int(index),dataset='train' if self.training else self.sources[index])

def collate(rows):
 texts=[r['text'] for r in rows]
 tokens=TOKENIZER(texts,add_special_tokens=True,padding='longest',pad_to_multiple_of=8,truncation=False,return_tensors='pt',return_token_type_ids=False)
 ids=tokens.input_ids;assert ids.shape[1]<=1024 and not torch.any(ids==3)
 labels=ids[:,1:].clone();labels[labels==1]=-100
 out=dict(pixel_values=torch.stack([r['pixel_values'] for r in rows]),decoder_input_ids=ids[:,:-1],decoder_attention_mask=tokens.attention_mask[:,:-1],labels=labels,reference_text=texts,ids=[r['id'] for r in rows],datasets=[r['dataset'] for r in rows])
 if rows[0]['teacher_pixel_values'] is not None:out['teacher_pixel_values']=torch.stack([r['teacher_pixel_values'] for r in rows])
 return out

def seed_worker(worker_id):
 seed=torch.initial_seed()%2**32;random.seed(seed);np.random.seed(seed);cv2.setNumThreads(1)

def loader(ds,batch,sampler=None,workers=2):
 return DataLoader(ds,batch_size=batch,sampler=sampler,shuffle=False,num_workers=workers,collate_fn=collate,pin_memory=True,persistent_workers=workers>0,prefetch_factor=1 if workers else None,worker_init_fn=seed_worker,timeout=120 if workers else 0)

def build_models(device):
 random.seed(CFG['seed']);np.random.seed(CFG['seed']);torch.manual_seed(CFG['seed']);torch.cuda.manual_seed_all(CFG['seed'])
 student=FormulaNet(copy.deepcopy(CFG['student_config'])).to(device)
 assert CFG['student_config']['pretrained'] is None and not CFG['student_config']['encoder']['pretrained']
 uc=OmegaConf.load(CFG['teacher_config']);uc.model.load_pretrained=False;uc.model.load_finetuned=False
 teacher=UniMERModel.from_config(uc.model)
 saved=torch.load(CFG['teacher_checkpoint'],map_location='cpu',weights_only=False);assert int(saved['epoch'])==CFG['teacher_epoch']-1
 teacher.load_state_dict(saved['model'],strict=True);del saved
 assert teacher.tokenizer.tokenizer.get_vocab()==TOKENIZER.get_vocab()
 teacher=teacher.to(device).float().eval();teacher.requires_grad_(False)
 assert all(p.dtype==torch.float32 for p in student.parameters()) and all(p.dtype==torch.float32 for p in teacher.parameters())
 gc.collect();ctypes.CDLL('libc.so.6').malloc_trim(0);torch.cuda.empty_cache()
 return student,teacher

def move(batch,device):return {k:v.to(device,non_blocking=True) if torch.is_tensor(v) else v for k,v in batch.items()}

def losses(student,teacher,batch):
 with torch.no_grad(),torch.autocast(device_type='cuda',enabled=False):
  teacher_logits=teacher.model.model(pixel_values=batch['teacher_pixel_values'].repeat(1,3,1,1),decoder_input_ids=batch['decoder_input_ids'],decoder_attention_mask=batch['decoder_attention_mask'],use_cache=False,return_dict=True).logits
 logits=student(pixel_values=batch['pixel_values'],decoder_input_ids=batch['decoder_input_ids'],decoder_attention_mask=batch['decoder_attention_mask'],use_cache=False,return_dict=True).logits
 assert logits.shape==teacher_logits.shape==(*batch['labels'].shape,160)
 assert logits.dtype==teacher_logits.dtype==torch.float32
 logits=logits.float();teacher_logits=teacher_logits.float().detach();mask=batch['labels']!=-100
 ce=F.cross_entropy(logits.reshape(-1,160),batch['labels'].reshape(-1),ignore_index=-100)
 t=CFG['temperature'];point=F.kl_div(F.log_softmax(logits/t,dim=-1),F.softmax(teacher_logits/t,dim=-1),reduction='none').sum(-1)
 kd=point.masked_select(mask).mean()*(t*t);loss=(1-CFG['kd_weight'])*ce+CFG['kd_weight']*kd
 assert torch.isfinite(loss) and torch.isfinite(ce) and torch.isfinite(kd)
 return loss,ce,kd

def atomic_json(path,data):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(path)

@torch.no_grad()
def verify_teacher_alignment(teacher,batch):
 ids=batch['decoder_input_ids'][:2];mask=batch['decoder_attention_mask'][:2];labels=batch['labels'][:2];images=batch['teacher_pixel_values'][:2]
 last=labels[:,-1:].clone();last[last==-100]=1;full=torch.cat([ids,last],dim=1);fullmask=torch.cat([mask,(last!=1).long()],dim=1)
 with torch.autocast('cuda',enabled=False):
  direct=teacher.model.model(pixel_values=images.repeat(1,3,1,1),decoder_input_ids=ids,decoder_attention_mask=mask,labels=labels,use_cache=False,return_dict=True)
  official=teacher.model(pixel_values=images,decoder_input_ids=full,decoder_attention_mask=fullmask,use_cache=False,return_dict=True)
 assert direct.logits.shape==(*labels.shape,160) and torch.allclose(direct.loss,official,atol=1e-4,rtol=1e-4)
 print('TEACHER_PREFIX_ALIGNMENT_VERIFIED',float(direct.loss),float(official),flush=True)

def probe(batch_size):
 device=torch.device('cuda:0');student,teacher=build_models(device);student.train()
 ds=PairedDataset(True)
 # Include real maximum-length examples to check memory, not just short formulas.
 lengths=[];offset=0
 for table in ds.tables:
  for i,text in enumerate(table['text'].to_pylist()):
   n=len(text.split())
   if n>=110:lengths.append((n,offset+i))
  offset+=len(table)
 lengths.sort(reverse=True);worst=[i for _,i in lengths[:max(1,batch_size)]]
 indices=(worst*((batch_size+len(worst)-1)//len(worst)))[:batch_size]
 batch=move(collate([ds[i] for i in indices]),device)
 optimizer=torch.optim.AdamW(student.parameters(),lr=CFG['learning_rate'],betas=CFG['betas'],weight_decay=CFG['weight_decay'])
 torch.cuda.reset_peak_memory_stats();times=[];values=[]
 for i in range(3):
  torch.cuda.synchronize();start=time.time();optimizer.zero_grad(set_to_none=True);loss,ce,kd=losses(student,teacher,batch);loss.backward();norm=torch.nn.utils.clip_grad_norm_(student.parameters(),1.0);assert torch.isfinite(norm);optimizer.step();torch.cuda.synchronize();times.append(time.time()-start);values.append([float(loss),float(ce),float(kd)])
 assert not any(p.grad is not None for p in teacher.parameters())
 # PAD masking invariant: arbitrarily altered teacher/student PAD logits must
 # contribute exactly zero. Identical distributions have zero token KL.
 test=torch.randn(2,5,160,device=device,requires_grad=True);target=torch.randn_like(test);mask=torch.tensor([[1,1,0,0,0],[1,1,1,0,0]],device=device,dtype=torch.bool)
 def masked(a,b):return F.kl_div(F.log_softmax(a/2,dim=-1),F.softmax(b/2,dim=-1),reduction='none').sum(-1)[mask].mean()*4
 before=masked(test,target);changed=test.detach().clone();changed[~mask]=10000;assert torch.allclose(before,masked(changed,target));assert abs(float(masked(test,test)))<1e-5
 result=dict(batch_size=batch_size,maximum_real_label_tokens=max(n for n,i in lengths),padded_decoder_length=batch['labels'].shape[1],losses=values,times=times,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,teacher_frozen=True,token_id_mapping_identical=True,pad_mask_verified=True,student_parameters=sum(p.numel() for p in student.parameters()),teacher_parameters=sum(p.numel() for p in teacher.parameters()),runtime=dict(torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__))
 atomic_json(EXP/f'probe_batch{batch_size}.json',result);print('PROBE_PASSED',json.dumps(result),flush=True)

@torch.no_grad()
def validate(student,ds,device,rank,world,epoch,out,smoke=False):
 student.eval();network=student.module if isinstance(student,DDP) else student
 if world>1:
  # generate() bypasses DDP.forward; explicitly use rank-0 BatchNorm buffers.
  for buffer in network.buffers():dist.broadcast(buffer,src=0)
 white_ids=[i for i,name in enumerate(ds.sources) if name=='laboratory_whiteboard']
 expected_ids=sorted(list(range(32))+white_ids[:32]) if smoke else list(range(len(ds)))
 assert not smoke or len(set(expected_ids))==64
 # Evaluation is inexpensive on CPU and uses no forked workers. Creating new
 # fork workers from the CUDA + pinned-memory training process is avoidable.
 indices=expected_ids[rank::world];dl=loader(ds,CFG['eval_batch_size'],indices,0);records=[]
 heartbeat('validation_loading')
 for n,b in enumerate(dl):
  heartbeat('validation_generate_'+str(n))
  b=move(b,device)
  generated=network.generate(b['pixel_values'],max_new_tokens=16 if smoke else CFG['generation_max_new_tokens'],num_beams=1,do_sample=False,eos_token_id=2,pad_token_id=1)
  texts=TOKENIZER.batch_decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)
  for i,seq in enumerate(generated):
   if 3 in seq.tolist():texts[i]='<INVALID_UNK> '+texts[i]
  for i,source,ref,pred in zip(b['ids'],b['datasets'],b['reference_text'],texts):records.append(dict(id=i,dataset=source,reference=ref,raw_reference=ref,prediction=pred))
  if n%20==0 or n+1==len(dl):
   progress=dict(epoch=epoch+1,rank=rank,batch=n+1,batches=len(dl),records=len(records),phase='decoded',utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
   atomic_json(out/f'validation_rank{rank}.json',progress);print('VALIDATION_PROGRESS',json.dumps(progress),flush=True)
  heartbeat('validation_loading_after_'+str(n))
 heartbeat('validation_gather')
 shards=[None]*world if rank==0 else None
 if world>1:dist.gather_object(records,shards,dst=0)
 else:shards=[records]
 summary=None
 if rank==0:
  heartbeat('validation_metrics')
  all_records=sorted([r for shard in shards for r in shard],key=lambda x:x['id']);expected=min(len(ds),64) if smoke else len(ds)
  assert len(all_records)==expected and [r['id'] for r in all_records]==expected_ids
  groups={name:dict(count=len(sub),**compute_metrics(sub)) for name in sorted({r['dataset'] for r in all_records}) if (sub:=[r for r in all_records if r['dataset']==name])}
  original=[r for r in all_records if r['dataset']!='laboratory_whiteboard']
  summary=dict(epoch=epoch+1,count=len(all_records),overall=compute_metrics(all_records),original_overall=compute_metrics(original),datasets=groups)
  atomic_json(out/'validation_latest.json',summary)
  with (out/'predictions_latest.jsonl').open('w') as f:
   for record in all_records:f.write(json.dumps(record,ensure_ascii=False)+'\n')
  print('VALIDATION_METRICS',json.dumps(summary),flush=True)
 if world>1:
  heartbeat('validation_summary_broadcast')
  box=[summary];dist.broadcast_object_list(box,src=0);summary=box[0]
 student.train();return summary

def train(smoke=False,resume=None,resume_test=False):
 start_watchdog()
 rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0));torch.cuda.set_device(local);device=torch.device('cuda',local)
 if world>1:dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=45))
 student,teacher=build_models(device);initial_fingerprint=float(next(student.parameters()).detach().float().sum())
 ds=PairedDataset(True);test=PairedDataset(False)
 gc.collect();ctypes.CDLL('libc.so.6').malloc_trim(0)
 sampler=DistributedSampler(ds,num_replicas=world,rank=rank,shuffle=True,seed=CFG['seed'],drop_last=False)
 dl=loader(ds,CFG['batch_size'],sampler,CFG['num_workers'])
 if world>1:student=DDP(student,device_ids=[local],broadcast_buffers=True)
 optimizer=torch.optim.AdamW(student.parameters(),lr=CFG['learning_rate'],betas=CFG['betas'],weight_decay=CFG['weight_decay'])
 steps_per_epoch=len(dl);total_steps=steps_per_epoch*CFG['epochs'];warmup=round(total_steps*CFG['warmup_ratio'])
 def lr_factor(step):
  if step<warmup:return max(1,step)/max(1,warmup)
  progress=min(1,(step-warmup)/max(1,total_steps-warmup));minimum=CFG['min_lr']/CFG['learning_rate'];return minimum+(1-minimum)*.5*(1+math.cos(math.pi*progress))
 scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=lr_factor)
 out=Path(CFG['output']+('_resume_test' if resume_test else '_smoke' if smoke else ''));out.mkdir(exist_ok=True)
 global_step=0;best_exp=-1.0;best_exp_ed=float('inf');best_ed=float('inf');start=time.time();start_epoch=0;pending_validation=False;epoch_train_losses=None
 if resume=='auto':
  candidates=[Path(CFG['output'])/n for n in ['last.ckpt','last_train.ckpt']]
  available=[p for p in candidates if p.exists()]
  assert available,'No checkpoint exists for automatic resume'
  resume=str(max(available,key=lambda p:p.stat().st_mtime_ns))
 if resume:
  saved=torch.load(resume,map_location='cpu',weights_only=False)
  assert saved['config']==CFG, 'Resume config differs from original experiment'
  network=student.module if isinstance(student,DDP) else student
  network.load_state_dict({k.removeprefix('model.'):v for k,v in saved['state_dict'].items()},strict=True)
  optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
  pending_validation=saved.get('phase')=='train_complete'
  epoch_train_losses=saved.get('mean_train_losses') if pending_validation else None
  start_epoch=int(saved['epoch'])+(0 if pending_validation else 1);global_step=int(saved['global_step'])
  assert global_step==(int(saved['epoch'])+1)*steps_per_epoch
  assert scheduler.last_epoch==global_step
  assert all(int(state['step'])==global_step for state in optimizer.state.values() if 'step' in state)
  rng=saved.get('rng_states_by_rank',[saved['rng_state']]*world)[rank]
  torch.set_rng_state(rng['torch']);torch.cuda.set_rng_state(rng['cuda'][0],device=device)
  np.random.set_state(rng['numpy']);random.setstate(rng['python'])
  prior=Path(CFG['output'])
  prior_best=json.loads((prior/'best_ExpRate_metrics.json').read_text());prior_ed=json.loads((prior/'best_token_ed_metrics.json').read_text())
  best_exp=prior_best['overall']['ExpRate'];best_exp_ed=prior_best['overall']['edit_distance'];best_ed=prior_ed['overall']['edit_distance']
  print('RESUME_STATE_RESTORED',json.dumps(dict(rank=rank,checkpoint=str(resume),completed_train_epochs=int(saved['epoch'])+1,pending_validation=pending_validation,global_step=global_step,lr=optimizer.param_groups[0]['lr'],best_ExpRate=best_exp,legacy_rng_note='Original checkpoints contain rank-0 RNG only. Worker augmentation restarts are not bit-for-bit replay.')),flush=True)
  del saved;gc.collect();ctypes.CDLL('libc.so.6').malloc_trim(0)

 if rank==0:
  manifest=dict(config=CFG,world_size=world,steps_per_epoch=steps_per_epoch,total_steps=total_steps,warmup_steps=warmup,train_count=len(ds),test_count=len(test),student_from_scratch=True,teacher_frozen=True,student_initial_parameter_sum=initial_fingerprint,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),python=sys.executable,torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__)
  if not smoke and not resume:assert not (out/'launch_manifest.json').exists(),'Fresh experiment already launched; explicit resume required'
  if resume:
   manifest.update(resumed_from=str(resume),resumed_global_step=global_step,start_epoch=start_epoch+1)
   manifest['runtime_recovery']=dict(validation_num_workers=0,train_loader_timeout_seconds=120,stall_timeout_seconds=300,checkpoint_before_validation=True)
   atomic_json(out/('resume_manifest_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json'),manifest)
  else:atomic_json(out/'launch_manifest.json',manifest)
  print('TRAINING_STARTED',json.dumps(manifest),flush=True)
 rank_rng_states=None
 def save_checkpoint(name,epoch,summary,phase='validated'):
  network=student.module if isinstance(student,DDP) else student
  state=dict(state_dict={'model.'+k:v.detach().cpu() for k,v in network.state_dict().items()},hyper_parameters=dict(model_config=CFG['student_config'],training_config=dict(generation=dict(max_new_tokens=256,num_beams=1))),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,global_step=global_step,config=CFG,metrics=summary,rng_state=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),numpy=np.random.get_state(),python=random.getstate()),teacher_weights_embedded=False)
  state.update(phase=phase,rng_states_by_rank=rank_rng_states,mean_train_losses=epoch_train_losses)
  path=out/name;tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)
 for epoch in range(start_epoch,start_epoch+(1 if smoke or resume_test else CFG['epochs']-start_epoch)):
  sampler.set_epoch(epoch);student.train();running=torch.zeros(3,device=device);epoch_start=time.time();tick=time.time()
  heartbeat('training_epoch_'+str(epoch+1))
  step=-1
  for step,batch in enumerate(() if pending_validation else dl):
   if (smoke or resume_test) and step>=4:break
   batch=move(batch,device)
   if (smoke or resume_test) and step==0:verify_teacher_alignment(teacher,batch)
   optimizer.zero_grad(set_to_none=True);loss,ce,kd=losses(student,teacher,batch);loss.backward();gradient=torch.nn.utils.clip_grad_norm_(student.parameters(),CFG['gradient_clip']);assert torch.isfinite(gradient);optimizer.step();scheduler.step();global_step+=1;running+=torch.stack([loss.detach(),ce.detach(),kd.detach()])
   heartbeat('training_step_'+str(global_step))
   if rank==0 and (step%50==0 or smoke or resume_test):
    torch.cuda.synchronize();seconds=(time.time()-tick)/(1 if step==0 or smoke or resume_test else 50);tick=time.time();progress=dict(epoch=epoch+1,epochs=CFG['epochs'],step=step+1,steps_per_epoch=steps_per_epoch,global_step=global_step,total_steps=total_steps,loss=float(loss),ce=float(ce),kd=float(kd),lr=optimizer.param_groups[0]['lr'],seconds_per_step=seconds,elapsed_seconds=time.time()-start,peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
    atomic_json(out/'progress.json',progress);print('TRAIN_PROGRESS',json.dumps(progress),flush=True)
  if world>1:dist.all_reduce(running)
  if not pending_validation:epoch_train_losses=(running/world/max(1,step if smoke or resume_test else len(dl))).tolist()
  assert not any(p.grad is not None for p in teacher.parameters())
  heartbeat('pre_validation_checkpoint')
  local_rng=dict(torch=torch.get_rng_state(),cuda=[torch.cuda.get_rng_state(device)],numpy=np.random.get_state(),python=random.getstate())
  rank_rng_states=[None]*world
  if world>1:dist.all_gather_object(rank_rng_states,local_rng)
  else:rank_rng_states=[local_rng]
  if rank==0 and not pending_validation:save_checkpoint('last_train.ckpt',epoch,None,'train_complete')
  if world>1:dist.barrier()
  summary=validate(student,test,device,rank,world,epoch,out,smoke)
  if resume_test:
   repeated=validate(student,test,device,rank,world,epoch,out,False)
   assert repeated==summary,'Repeated full validation changed deterministic results'
   print('RESUME_REPEATED_FULL_VALIDATION_PASSED',rank,summary['count'],flush=True)
  local_rng=dict(torch=torch.get_rng_state(),cuda=[torch.cuda.get_rng_state(device)],numpy=np.random.get_state(),python=random.getstate())
  if world>1:dist.all_gather_object(rank_rng_states,local_rng)
  else:rank_rng_states=[local_rng]
  pending_validation=False;heartbeat('post_validation_checkpoint')
  if rank==0:
   improved_exp=summary['overall']['ExpRate']>best_exp or (summary['overall']['ExpRate']==best_exp and summary['overall']['edit_distance']<best_exp_ed);improved_ed=summary['overall']['edit_distance']<best_ed
   if improved_exp:best_exp=summary['overall']['ExpRate'];best_exp_ed=summary['overall']['edit_distance'];save_checkpoint('best_ExpRate.ckpt',epoch,summary);atomic_json(out/'best_ExpRate_metrics.json',summary)
   if improved_ed:best_ed=summary['overall']['edit_distance'];save_checkpoint('best_token_ed.ckpt',epoch,summary);atomic_json(out/'best_token_ed_metrics.json',summary)
   save_checkpoint('last.ckpt',epoch,summary)
   with (out/'metrics_history.jsonl').open('a') as f:f.write(json.dumps(dict(summary,epoch_seconds=time.time()-epoch_start,mean_train_losses=epoch_train_losses))+'\n')
   print('EPOCH_COMPLETE',epoch+1,'seconds',time.time()-epoch_start,flush=True)
  if world>1:dist.barrier()
 if rank==0:atomic_json(out/'completed.json',dict(epochs=1 if smoke or resume_test else CFG['epochs'],global_step=global_step,elapsed_seconds=time.time()-start,best_ExpRate=best_exp,best_token_ed=best_ed));print('TRAINING_COMPLETE',flush=True)
 if world>1:dist.destroy_process_group()

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--probe',type=int);parser.add_argument('--smoke',action='store_true');parser.add_argument('--resume');parser.add_argument('--resume-test',action='store_true');args=parser.parse_args()
 if args.probe:probe(args.probe)
 else:train(args.smoke,args.resume,args.resume_test)
