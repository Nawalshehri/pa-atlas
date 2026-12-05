import json,numpy as np,onnxruntime as ort,time,sys
from tokenizers import Tokenizer
M='/home/claude/dl/e5/package/'
tok=Tokenizer.from_file(M+'tokenizer.json'); tok.enable_truncation(256); tok.enable_padding(pad_id=1,pad_token='<pad>')
so=ort.SessionOptions(); so.intra_op_num_threads=2
s=ort.InferenceSession(M+'model_quantized.onnx',so)
names=[i.name for i in s.get_inputs()]
def emb(texts):
    enc=tok.encode_batch(texts)
    ids=np.array([e.ids for e in enc],dtype=np.int64); am=np.array([e.attention_mask for e in enc],dtype=np.int64)
    feed={'input_ids':ids,'attention_mask':am}
    if 'token_type_ids' in names: feed['token_type_ids']=np.zeros_like(ids)
    h=s.run(None,feed)[0]; m=am[...,None]
    v=(h*m).sum(1)/m.sum(1); return v/np.linalg.norm(v,axis=1,keepdims=True)
if __name__=='__main__':
    C=json.load(open('build/corpus.json'))
    texts=['passage: '+c['t']+'. '+(c['a'] or ' '.join(c['kw'])) for c in C]
    order=np.argsort([len(t) for t in texts]); out=np.zeros((len(texts),384),np.float32); t0=time.time()
    for i in range(0,len(texts),32):
        b=order[i:i+32]; out[b]=emb([texts[k] for k in b])
        if i%3200==0: print(i,round(time.time()-t0),flush=True)
    np.save('build/emb.npy',out); print('DONE',round(time.time()-t0))
