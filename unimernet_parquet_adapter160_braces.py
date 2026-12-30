"""Read-only Parquet/tokenizer integration for the official UniMERNet trainer."""
import json
from pathlib import Path
from io import BytesIO
import collections
import os
# The official BLEU module is already cached on this training server.
os.environ.setdefault('HF_EVALUATE_OFFLINE','1')
import torch
import pyarrow as pa
import pyarrow.parquet as pq
import cv2
cv2.setNumThreads(1)
from PIL import Image
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast

ROOT=Path(os.environ['TEXO_ROOT'])
DICT=Path(os.environ['TEXO_DICT'])
CACHE=Path(os.environ['TEXO_CACHE'])

class FormulaParquetDataset(Dataset):
    def __init__(self, directory, processor, split):
        self.directory=Path(directory);self.vis_processor=processor;self.split=split
        self.paths=sorted(self.directory.glob('*.parquet'))
        cache_manifest=json.loads((CACHE/'manifest.json').read_text())
        self._mapped_files=[]
        self.tables=[];self.ends=[];self.sources=[];total=0
        self._test_index={}
        if split=='eval':
            for line in (ROOT/'test_index.jsonl').read_text().splitlines():
                r=json.loads(line);key=(r['parquet'],r['row_in_file'])
                assert key not in self._test_index,key
                self._test_index[key]=r
        for p in self.paths:
            # Uncompressed IPC buffers are mapped read-only: all ranks and
            # loader workers share the same physical file-cache pages.
            expected=cache_manifest['sources'][split][p.name]
            assert expected['size']==p.stat().st_size and expected['mtime_ns']==p.stat().st_mtime_ns,(p,'stale runtime cache')
            mapped=pa.memory_map(expected['image_cache'],'r')
            labelmap=pa.memory_map(expected['labels_cache'],'r')
            self._mapped_files.extend([mapped,labelmap])
            image_table=pa.ipc.open_file(mapped).read_all()
            label_table=pa.ipc.open_file(labelmap).read_all()
            assert len(image_table)==expected['image_cache_rows']
            assert len(label_table)==expected['rows']
            pieces=[]
            for start,length in expected['image_ranges']:
                pieces.extend(image_table['image'].slice(start,length).chunks)
            images=pa.chunked_array(pieces,type=pa.binary())
            assert len(images)==len(label_table)
            table=pa.table({'image':images,'text':label_table['text']})
            assert len(table)==expected['rows']
            self.tables.append(table);total+=len(table);self.ends.append(total)
            for i in range(len(table)):
                if split=='eval':
                    r=self._test_index[(p.name,i)]
                    assert r['text']==table['text'][i].as_py(),(p.name,i,'index/text mismatch')
                    self.sources.append(r.get('dataset','unknown'))
        assert total==({'train':1168984,'eval':32739}[split]),(split,total)
        print(f'PARQUET_READY split={split} rows={total} files={len(self.paths)}',flush=True)

    def __len__(self):return self.ends[-1]

    def __getitem__(self,index):
        import bisect
        file_no=bisect.bisect_right(self.ends,index)
        local=index-(self.ends[file_no-1] if file_no else 0);t=self.tables[file_no]
        raw=t['image'][local].as_py()
        if isinstance(raw,dict):raw=raw['bytes']
        with Image.open(BytesIO(raw)) as im:processed=self.vis_processor(im.convert('RGB'))
        if processed is None:raise RuntimeError(f'Invalid image at {self.paths[file_no]}:{local}')
        return {'image':processed,'text_input':t['text'][local].as_py(),'id':int(index)}

    def collater(self,samples):
        return {'image':torch.stack([s['image'] for s in samples]),'text_input':[s['text_input'] for s in samples],'id':[s['id'] for s in samples]}

def install():
    from unimernet.models.unimernet.encoder_decoder import DonutTokenizer
    from unimernet.datasets.builders.formula import FormulaRecTrainBuilder,FormulaRecEvalBuilder
    def tokenizer_init(self,path):
        self.tokenizer=PreTrainedTokenizerFast.from_pretrained(path,local_files_only=True)
        assert len(self.tokenizer)==160 and self.tokenizer.vocab_size==160
        self.max_seq_len=1536
        self.pad_token_id=self.tokenizer.pad_token_id;self.bos_token_id=self.tokenizer.bos_token_id;self.eos_token_id=self.tokenizer.eos_token_id
        assert (self.bos_token_id,self.pad_token_id,self.eos_token_id)==(0,1,2)
    DonutTokenizer.__init__=tokenizer_init
    def train_build(self):
        self.build_processors()
        return {'train':FormulaParquetDataset(self.config.build_info.images,self.vis_processors['train'],'train')}
    def eval_build(self):
        self.build_processors()
        ds=FormulaParquetDataset(self.config.build_info.images,self.vis_processors['eval'],'eval')
        # Only the main process uses this lookup after distributed result merge.
        global EVAL_SOURCES
        EVAL_SOURCES=ds.sources
        return {'eval':ds}
    FormulaRecTrainBuilder.build_datasets=train_build;FormulaRecEvalBuilder.build_datasets=eval_build
    # Add interpretable exact-match results without changing official BLEU/ED selection.
    from unimernet.tasks.unimernet_train import UniMERNet_Train
    from unimernet.common.dist_utils import main_process
    from unimernet.common.registry import registry
    original=UniMERNet_Train._report_metrics
    @main_process
    def report(self,eval_result_file,split_name):
        scores=original(self,eval_result_file,split_name)
        data=json.loads(Path(eval_result_file).read_text());buckets=collections.defaultdict(list)
        for r in data:buckets[EVAL_SOURCES[int(r['id'])]].append(r)
        def exact(rs):return sum(r['pred_token']==r['truth_token'] for r in rs)/len(rs)
        scores['ExpRate']=exact(data)
        extra={'count':len(data),'ExpRate':scores['ExpRate'],'official_metrics':scores,'datasets':{k:{'count':len(v),'ExpRate':exact(v)} for k,v in buckets.items()}}
        dest=Path(registry.get_path('output_dir'));(dest/'val_metrics_last.json').write_text(json.dumps(extra,indent=2))
        print('VALIDATION_EXACT',json.dumps(extra),flush=True)
        return scores
    UniMERNet_Train._report_metrics=report

