"""Export current last.ckpt as one standard ONNX graph: encoder + greedy Loop."""
from pathlib import Path
import sys,io,json,time,hashlib,copy,shutil,re
import numpy as np
import torch
import onnx
from onnx import helper as H,TensorProto as T,numpy_helper as NH,compose
import onnxruntime as ort
import pyarrow.parquet as pq
from PIL import Image
import os
sys.path.insert(0,os.environ['TEXO_SOURCE'])
from texo.model.formulanet import FormulaNet
from texo.data.processor.image_processor import EvalMERImageProcessor

class Encoder(torch.nn.Module):
 def __init__(self,m):super().__init__();self.encoder=m.encoder;self.projection=m.enc_to_dec_proj
 def forward(self,pixel_values):return self.projection(self.encoder(pixel_values=pixel_values).last_hidden_state)
class Decoder(torch.nn.Module):
 def __init__(self,m):super().__init__();self.decoder=m.decoder
 def forward(self,input_ids,memory):
  return self.decoder(input_ids=input_ids,encoder_hidden_states=memory,use_cache=False,return_dict=False)[0][:,-1,:]

def constant(name,value):return NH.from_array(np.asarray(value),name=name)
torch.set_num_threads(4)
torch.set_num_threads(2)
run=Path(os.environ['TEXO_EXPORT_DIR'])
(run/'onnx').mkdir(parents=True,exist_ok=True)
source=Path(os.environ['TEXO_CHECKPOINT'])
c=torch.load(source,map_location='cpu',weights_only=False)
epoch=int(c['epoch']);step=int(c['global_step'])
out=run/'uncached';out.mkdir(parents=True,exist_ok=True)
cfg=copy.deepcopy(c['hyper_parameters']['model_config']);cfg['tokenizer_path']=os.environ['TEXO_DICT'];cfg['pretrained']=None;cfg['encoder']['pretrained']='';cfg['decoder']['_attn_implementation']='eager'
m=FormulaNet(cfg).float().eval();m.load_state_dict({k.removeprefix('model.'):v for k,v in c['state_dict'].items()},strict=True)
assert cfg['decoder']['vocab_size']==160
base_dir=out
out=run/'cached';out.mkdir(exist_ok=True)
torch.manual_seed(42)
with torch.no_grad():
 enc=Encoder(m).eval();example=torch.randn(1,3,192,672)
 torch.onnx.export(enc,(example,),out/'encoder_part.onnx',input_names=['pixel_values'],output_names=['memory'],opset_version=17,dynamo=False)


class Cross(torch.nn.Module):
 def __init__(self,m):super().__init__();self.layers=m.decoder.model.decoder.layers
 def forward(self,memory):
  result=[]
  for layer in self.layers:
   a=layer.encoder_attn
   for proj in [a.k_proj,a.v_proj]:result.append(proj(memory).view(1,-1,16,24).transpose(1,2))
  return tuple(result)

class Cached(torch.nn.Module):
 def __init__(self,m):super().__init__();self.decoder=m.decoder
 def forward(self,input_ids,memory,k0,v0,k1,v1,ck0,cv0,ck1,cv1):
  output=self.decoder(input_ids=input_ids[:,-1:],encoder_hidden_states=memory,past_key_values=((k0,v0,ck0,cv0),(k1,v1,ck1,cv1)),use_cache=True,return_dict=True)
  return (output.logits[:,-1,:],output.past_key_values[0][0],output.past_key_values[0][1],output.past_key_values[1][0],output.past_key_values[1][1])

opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1;opts.log_severity_level=3
with torch.no_grad():
 memory=torch.randn(1,126,384);cross=Cross(m).eval();ck=cross(memory);cached=Cached(m).eval()
 past=[torch.randn(1,16,3,24) for _ in range(4)]
 names=['input_ids','memory','k0','v0','k1','v1','ck0','cv0','ck1','cv1']
 outputs=['next_logits','pk0','pv0','pk1','pv1']
 dynamic={'input_ids':{1:'prefix_length'}}
 dynamic.update({n:{2:'past_length'} for n in names[2:6]});dynamic.update({n:{2:'present_length'} for n in outputs[1:]})
 torch.onnx.export(cached,(torch.tensor([[0,4,5,6]]),memory,*past,*ck),out/'decoder_cached_part.onnx',input_names=names,output_names=outputs,dynamic_axes=dynamic,opset_version=17,dynamo=False)
 torch.onnx.export(cross,(memory,),out/'cross_cache_part.onnx',input_names=['memory'],output_names=['ck0','cv0','ck1','cv1'],opset_version=17,dynamo=False)

d0=onnx.load(out/'decoder_cached_part.onnx');ds=ort.InferenceSession(d0.SerializeToString(),sess_options=opts,providers=['CPUExecutionProvider'])
with torch.no_grad():
 for length in [0,1,7,31,127]:
  ids=torch.randint(3,160,(1,length+1));ps=[torch.randn(1,16,length,24) for _ in range(4)]
  expected=cached(ids,memory,*ps,*ck)
  feed=dict(zip(names,[ids.numpy(),memory.numpy(),*[v.numpy() for v in ps],*[v.numpy() for v in ck]]));feed={v.name:feed[v.name] for v in ds.get_inputs()}
  actual=ds.run(None,feed)
  for a,b in zip(actual,expected):np.testing.assert_allclose(a,b.numpy(),atol=0.0003,rtol=0.003)
print('CACHE_DYNAMIC_LENGTH_CHECKS_OK',flush=True)
e=compose.add_prefix(onnx.load(out/'encoder_part.onnx'),'e_');crossgraph=compose.add_prefix(onnx.load(out/'cross_cache_part.onnx'),'c_');d=compose.add_prefix(d0,'d_')
nodes=list(e.graph.node)+[H.make_node('Identity',['e_memory'],['c_memory']),H.make_node('Identity',['e_memory'],['d_memory'])]+list(crossgraph.graph.node)
for name in ['ck0','cv0','ck1','cv1']:nodes.append(H.make_node('Identity',['c_'+name],['d_'+name]))
body_nodes=list(d.graph.node)+[
 H.make_node('ArgMax',['d_next_logits'],['raw_next'],axis=1,keepdims=1),
 H.make_node('Equal',['iteration','final_iteration'],['at_limit']),
 H.make_node('Where',['at_limit','eos_matrix','raw_next'],['next_token']),
 H.make_node('Concat',['d_input_ids','next_token'],['new_ids'],axis=1),
 H.make_node('Equal',['next_token','eos_matrix'],['is_eos']),
 H.make_node('Squeeze',['is_eos','squeeze_axes'],['eos_scalar']),
 H.make_node('Not',['eos_scalar'],['continue_decoding'])]
body_inputs=[H.make_tensor_value_info('iteration',T.INT64,[]),H.make_tensor_value_info('condition_in',T.BOOL,[]),H.make_tensor_value_info('d_input_ids',T.INT64,[1,'prefix_length'])]
body_outputs=[H.make_tensor_value_info('continue_decoding',T.BOOL,[]),H.make_tensor_value_info('new_ids',T.INT64,[1,'next_length'])]
for name in ['k0','v0','k1','v1']:body_inputs.append(H.make_tensor_value_info('d_'+name,T.FLOAT,[1,16,'past_length',24]))
for name in ['pk0','pv0','pk1','pv1']:body_outputs.append(H.make_tensor_value_info('d_'+name,T.FLOAT,[1,16,'present_length',24]))
body=H.make_graph(body_nodes,'cached_greedy',body_inputs,body_outputs,list(d.graph.initializer)+[constant('final_iteration',np.int64(255)),constant('eos_matrix',np.array([[2]],np.int64)),constant('squeeze_axes',np.array([0,1],np.int64))])
nodes.append(H.make_node('Loop',['max_steps','initial_condition','bos_ids','empty_cache','empty_cache','empty_cache','empty_cache'],['token_ids','final_k0','final_v0','final_k1','final_v1'],body=body))
initializers=list(e.graph.initializer)+list(crossgraph.graph.initializer)+[constant('max_steps',np.int64(256)),constant('initial_condition',np.bool_(True)),constant('bos_ids',np.array([[0]],np.int64)),constant('empty_cache',np.zeros((1,16,0,24),np.float32))]
graph=H.make_graph(nodes,'TEXO_full160_single_file_KV_cache',[H.make_tensor_value_info('e_pixel_values',T.FLOAT,[1,3,192,672])],[H.make_tensor_value_info('token_ids',T.INT64,[1,'generated_length'])],initializers)
graph.input[0].name='pixel_values'
for n in graph.node:
 for j,name in enumerate(n.input):
  if name=='e_pixel_values':n.input[j]='pixel_values'
model=H.make_model(graph,opset_imports=[H.make_opsetid('',17)],producer_name='TEXO single-file cached greedy');model.ir_version=9
base=onnx.load(base_dir/'texo_full_greedy.onnx');props={p.key:p.value for p in base.metadata_props};props['cache']='self attention KV carried in Loop; cross attention KV computed once';H.set_model_props(model,props)
onnx.checker.check_model(model,full_check=True)
target=out/'texo_160.onnx';onnx.save_model(model,target,save_as_external_data=False)
def forced(g,steps):
 g=copy.deepcopy(g)
 for j,t in enumerate(g.graph.initializer):
  if t.name=='max_steps':g.graph.initializer[j].CopyFrom(constant('max_steps',np.int64(steps)))
 b=next(a.g for n in g.graph.node if n.op_type=='Loop' for a in n.attribute if a.name=='body')
 for j,n in enumerate(b.node):
  if 'continue_decoding' in n.output:b.node[j].CopyFrom(H.make_node('Constant',[],['continue_decoding'],value=NH.from_array(np.array(True,np.bool_))))
 return ort.InferenceSession(g.SerializeToString(),sess_options=opts,providers=['CPUExecutionProvider'])
report=[]
for steps in [5,10,20,50,128,256]:
 s1=forced(base,steps);s2=forced(model,steps)
 for seed in [42,43]:
  x=np.random.RandomState(seed).randn(1,3,192,672).astype(np.float32)
  a=s1.run(None,{'pixel_values':x})[0];b=s2.run(None,{'pixel_values':x})[0]
  assert np.array_equal(a,b),(steps,seed,a.tolist(),b.tolist())
 report.append({'steps':steps,'two_inputs_exact':True});print('EXACT_TOKENS',steps,flush=True)
# Natural EOS termination must also agree.
s1=ort.InferenceSession(base.SerializeToString(),sess_options=opts,providers=['CPUExecutionProvider']);s2=ort.InferenceSession(str(target),sess_options=opts,providers=['CPUExecutionProvider'])
for seed in [42,43]:
 x=np.random.RandomState(seed).randn(1,3,192,672).astype(np.float32)
 assert np.array_equal(s1.run(None,{'pixel_values':x})[0],s2.run(None,{'pixel_values':x})[0])
samples=[];processor=EvalMERImageProcessor({'height':192,'width':672})
root=Path(os.environ['TEXO_TEST_ROOT'])
index=[json.loads(line)for line in(root.parent/'test_index.jsonl').open()]
import collections
groups=collections.defaultdict(list)
for record in index:groups[record['dataset']].append(record)
for dataset,rows in sorted(groups.items()):
 for record in [rows[0],rows[len(rows)//2],rows[-1]]:
  f=root/record['parquet'];pf=pq.ParquetFile(f);local=record['row_in_file'];rg=0
  while local>=pf.metadata.row_group(rg).num_rows:local-=pf.metadata.row_group(rg).num_rows;rg+=1
  row=pf.read_row_group(rg,columns=['image','text']).slice(local,1).to_pylist()[0]
  im=Image.open(io.BytesIO(row['image'])).convert('RGB');tensor=processor(im).unsqueeze(0)
  samples.append((f.name,rg,local,row['text'],tensor))
real_checks=[]
with torch.no_grad():
 for name,rg,row,reference,tensor in samples:
  a=s1.run(None,{'pixel_values':tensor.numpy()})[0]
  b=s2.run(None,{'pixel_values':tensor.numpy()})[0]
  expected=m.generate(tensor,max_new_tokens=256,num_beams=1,do_sample=False,eos_token_id=2,pad_token_id=1).numpy()
  assert np.array_equal(a,b) and np.array_equal(b,expected),('REAL_SAMPLE_MISMATCH',name,rg,row)
  real_checks.append({'file':name,'row_group':rg,'row':row,'tokens':int(b.shape[1]),'onnx_cached_vs_uncached_vs_pytorch_exact':True})
  print('REAL_EXACT',len(real_checks),len(samples),int(b.shape[1]),flush=True)
(out/'real_validation.json').write_text(json.dumps(real_checks,indent=2))
manifest={'model':str(target),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'kv_cache':True,'single_file':True,'external_cache_io':False,'status':'160-vocabulary distillation student snapshot; strict checkpoint loading','forced_length_validation':report,'natural_eos_validation':True,'encoder':'FP32 original HGNetV2 unchanged','decoder':'same FP32 weights; self/cross KV cache enabled'}
(out/'manifest_kvcache.json').write_text(json.dumps(manifest,indent=2));print('COMPLETE',json.dumps(manifest),flush=True)
