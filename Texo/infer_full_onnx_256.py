"""One-image inference. Vocabulary is loaded from ONNX metadata, no external dictionary."""
import argparse,json,time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageOps
import onnxruntime as ort

def preprocess(image):
 image=image.convert('RGB')
 gray=np.asarray(image.convert('L'),dtype=np.uint8)
 lo,hi=int(gray.min()),int(gray.max())
 if hi!=lo:
  normalized=(gray-lo)/(hi-lo)*255
  coords=cv2.findNonZero((normalized<200).astype(np.uint8)*255)
  if coords is not None:
   x,y,w,h=cv2.boundingRect(coords);image=image.crop((x,y,x+w,y+h))
 scale=min(864/image.width,224/image.height)
 size=(max(1,round(image.width*scale)),max(1,round(image.height*scale)))
 image=image.resize(size,Image.Resampling.BICUBIC,reducing_gap=3.0)
 dw,dh=896-image.width,256-image.height
 image=ImageOps.expand(image,(dw//2,dh//2,dw-dw//2,dh-dh//2),fill='white')
 gray=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
 rgb=np.repeat(gray[:,:,None],3,axis=2).astype(np.float32)
 mean=np.float32(0.7931)*np.float32(255)
 denominator=np.float32(1)/(np.float32(0.1738)*np.float32(255))
 rgb=(rgb-mean)*denominator
 return np.ascontiguousarray(rgb.transpose(2,0,1)[None])

def decode(ids,vocab):
 inverse={int(v):k for k,v in vocab.items()}
 text=' '.join(inverse.get(int(i),'<unk>') for i in ids if int(i) not in (0,1,2,3))
 if 3 in ids:text='<INVALID_UNK> '+text
 return text

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--model',type=Path,default=Path(__file__).with_name('texo_full_greedy.onnx'))
 p.add_argument('--image',type=Path,required=True)
 p.add_argument('--provider',choices=['cpu','cuda'],default='cpu')
 p.add_argument('--threads',type=int,default=4)
 args=p.parse_args()
 providers=['CPUExecutionProvider']
 if args.provider=='cuda':
  if 'CUDAExecutionProvider' not in ort.get_available_providers():raise RuntimeError('This ONNX Runtime installation does not provide CUDAExecutionProvider')
  providers=['CUDAExecutionProvider','CPUExecutionProvider']
 opts=ort.SessionOptions();opts.intra_op_num_threads=args.threads;opts.inter_op_num_threads=1
 session=ort.InferenceSession(str(args.model),sess_options=opts,providers=providers)
 metadata=session.get_modelmeta().custom_metadata_map
 vocab=json.loads(metadata['vocab_json'])
 with Image.open(args.image) as image:x=preprocess(image)
 start=time.perf_counter();ids=session.run(['token_ids'],{'pixel_values':x})[0][0];seconds=time.perf_counter()-start
 print(decode(ids.tolist(),vocab))
 print(json.dumps({'inference_seconds':round(seconds,4),'tokens_including_special':len(ids),'checkpoint_epoch':metadata['epoch_human'],'checkpoint_step':metadata['global_step']},ensure_ascii=False))
if __name__=='__main__':main()
