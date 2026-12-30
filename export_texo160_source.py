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
def main():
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
 print('SNAPSHOT',epoch+1,step,'decoder_attention',type(m.decoder.model.decoder.layers[0].self_attn).__name__,flush=True)
 torch.manual_seed(42);x=torch.randn(1,3,192,672);enc=Encoder(m).eval();dec=Decoder(m).eval()
 with torch.no_grad():memory=enc(x)
 torch.onnx.export(enc,(x,),out/'encoder_part.onnx',input_names=['pixel_values'],output_names=['memory'],opset_version=17,dynamo=False)
 torch.onnx.export(dec,(torch.tensor([[0,12,22]]),memory),out/'decoder_part.onnx',input_names=['input_ids','memory'],output_names=['next_logits'],dynamic_axes={'input_ids':{1:'prefix_length'}},opset_version=17,dynamo=False)
 e=compose.add_prefix(onnx.load(out/'encoder_part.onnx'),'e_');d=compose.add_prefix(onnx.load(out/'decoder_part.onnx'),'d_')
 # Decoder weights occur once in the Loop body; no 256-fold graph unrolling.
 body_nodes=list(d.graph.node)+[
  H.make_node('ArgMax',['d_next_logits'],['raw_next'],axis=1,keepdims=1),
  H.make_node('Equal',['iteration','final_iteration'],['at_limit']),
  H.make_node('Where',['at_limit','eos_matrix','raw_next'],['next_token']),
  H.make_node('Concat',['d_input_ids','next_token'],['new_ids'],axis=1),
  H.make_node('Equal',['next_token','eos_matrix'],['is_eos']),
  H.make_node('Squeeze',['is_eos','squeeze_axes'],['eos_scalar']),
  H.make_node('Not',['eos_scalar'],['continue_decoding'])]
 body=H.make_graph(body_nodes,'autoregressive_greedy',[
  H.make_tensor_value_info('iteration',T.INT64,[]),H.make_tensor_value_info('condition_in',T.BOOL,[]),H.make_tensor_value_info('d_input_ids',T.INT64,[1,'prefix_length'])],
  [H.make_tensor_value_info('continue_decoding',T.BOOL,[]),H.make_tensor_value_info('new_ids',T.INT64,[1,'next_length'])],
  list(d.graph.initializer)+[constant('final_iteration',np.int64(255)),constant('eos_matrix',np.array([[2]],dtype=np.int64)),constant('squeeze_axes',np.array([0,1],dtype=np.int64))])
 nodes=list(e.graph.node)+[H.make_node('Identity',['e_memory'],['d_memory']),H.make_node('Loop',['max_steps','initial_condition','bos_ids'],['token_ids'],body=body)]
 graph=H.make_graph(nodes,'TEXO_encoder_decoder_greedy',[H.make_tensor_value_info('e_pixel_values',T.FLOAT,[1,3,192,672])],[H.make_tensor_value_info('token_ids',T.INT64,[1,'generated_length'])],
  list(e.graph.initializer)+[constant('max_steps',np.int64(256)),constant('initial_condition',np.bool_(True)),constant('bos_ids',np.array([[0]],dtype=np.int64))])
 graph.input[0].name='pixel_values'
 for node in graph.node:
  for j,name in enumerate(node.input):
   if name=='e_pixel_values':node.input[j]='pixel_values'
 model=H.make_model(graph,opset_imports=[H.make_opsetid('',17)],producer_name='TEXO single-file greedy exporter')
 model.ir_version=min(e.ir_version,d.ir_version,9)
 dictionary=Path(cfg['tokenizer_path']);vocab=json.loads((dictionary/'vocab.json').read_text())
 meta={'epoch_zero_based':str(epoch),'epoch_human':str(epoch+1),'global_step':str(step),'checkpoint':str(source),'generation':'greedy; max_new_tokens=256; EOS=2; BOS=0; forced EOS at final step','input':'float32[1,3,192,672], externally cropped/resized/white padded/gray normalized','vocab_json':json.dumps(vocab,ensure_ascii=False),'preprocessing':'foreground crop normalized grayscale threshold200; margin16; bicubic reducing_gap3; white centered canvas; normalize mean0.7931 std0.1738','cache':'prefix recomputation, no KV cache'}
 H.set_model_props(model,meta);target=out/'texo_full_greedy.onnx'
 onnx.checker.check_model(model,full_check=True);onnx.save_model(model,target,save_as_external_data=False)
 print('EXPORTED',str(target),target.stat().st_size,flush=True)
 opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1;opts.log_severity_level=3
 sess=ort.InferenceSession(str(target),sess_options=opts,providers=['CPUExecutionProvider'])
 dsession=ort.InferenceSession(str(out/'decoder_part.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
 # Dynamic prefix lengths, including the first BOS-only step and long prefixes.
 logit_checks=[]
 with torch.no_grad():
  for length in [1,2,7,32,128,256]:
   ids=torch.randint(4,cfg['decoder']['vocab_size'],(1,length));ids[0,0]=0
   pt=dec(ids,memory).numpy();ot=dsession.run(None,{'input_ids':ids.numpy(),'memory':memory.numpy()})[0]
   np.testing.assert_allclose(pt,ot,rtol=0.003,atol=0.0003)
   logit_checks.append({'prefix_length':length,'max_absolute_error':float(np.abs(pt-ot).max())})
 print('DYNAMIC_PREFIX_CHECKS_OK',flush=True)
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
 results=[]
 with torch.no_grad():
  for name,rg,row,reference,tensor in samples:
   start=time.perf_counter();expected=m.generate(tensor,max_new_tokens=256,num_beams=1,do_sample=False,eos_token_id=2,pad_token_id=1).numpy();ptsec=time.perf_counter()-start
   start=time.perf_counter();actual=sess.run(None,{'pixel_values':tensor.numpy()})[0];ortsec=time.perf_counter()-start
   ok=np.array_equal(actual,expected)
   result={'file':name,'row_group':rg,'row':row,'tokens':int(actual.shape[1]),'exact_match':bool(ok),'pytorch_seconds':ptsec,'onnx_cpu_seconds':ortsec,'reference':reference,'pytorch_ids':expected.tolist(),'onnx_ids':actual.tolist()};results.append(result)
   (out/'validation.json').write_text(json.dumps({'epoch':epoch+1,'step':step,'logit_checks':logit_checks,'samples':results},ensure_ascii=False,indent=2))
   print('SAMPLE',len(results),len(samples),'tokens',actual.shape[1],'match',ok,flush=True)
   assert ok,'ONNX token sequence differs from PyTorch generate'
 # Model is truly self-contained: no external tensors or custom operators.
 assert not any(t.data_location==T.EXTERNAL for t in model.graph.initializer)
 for t in body.initializer:assert t.data_location!=T.EXTERNAL
 manifest={'model':str(target),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'checkpoint_epoch':epoch+1,'global_step':step,'test_samples':len(results),'all_token_ids_exact':True,'max_new_tokens':256,'providers_tested':['CPUExecutionProvider'],'input_shape':[1,3,192,672],'output':'int64 token_ids including BOS/EOS','single_file_weights':True,'kv_cache':False,'preprocessing_in_graph':False,'vocabulary_embedded':True,'vocab_size':len(vocab),'checkpoint':str(source)}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2));(run/'onnx/latest_export.txt').write_text(str(out))
 print('COMPLETE',json.dumps(manifest),flush=True)
if __name__=='__main__':main()
