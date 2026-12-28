"""File-only model entry. Given audio and optionally a still or a pair of frames, return a proposal.
Never opens a microphone, enumerates windows, clicks or authorizes a proposal.
"""
from pathlib import Path
import argparse,json,sys
from livecu.pcm import *
from livecu.speech import Frontend,Segmenter

def encode_audio(front,wav,mode='direct'):
    if not FRAME<=len(wav)<=RATE*7:raise ValueError('Expected one 20 ms to 7 s instruction')
    final=[]
    vad=Segmenter(lambda t:1,lambda p:final.append(p) if p.final else None)
    for block in chunks(np.pad(wav,(0,FRAME*(vad.tail+1)))):vad.push(block)
    if len(final)!=1 or final[0].reason:
        raise ValueError('Expect a single non-silent utterance, detected '+str(len(final)))
    return front.process(final[0].samples,mode)
def image_file(name):
    import cv2
    raw=np.fromfile(name,dtype=np.uint8)
    a=cv2.imdecode(raw,cv2.IMREAD_COLOR)
    if a is None or a.size>54000000 or min(a.shape[:2])<10:raise ValueError('Please provide a readable screenshot under 18 megapixels')
    return a
def batch_predict(model,vision,sig,image,prior=None,interval_ms=67.):
    from livecu.policy import Policy,observe,Frame,parse_xy
    from time import perf_counter as clock
    if not sig.executable:return {'decision':sig.decision,'point':None}
    if prior is not None and image.shape!=prior.shape:raise ValueError('The two input images must have equal dimensions')
    if not 0.<interval_ms<=60000:raise ValueError('Frame separation outside (0, 60000] ms')
    def static(a,t):
        # File-backed observation, no live window identity or click permit.
        return Frame(a,t,t,(0,0,a.shape[1],a.shape[0]),0,0)
    t=clock()
    observation=observe(vision,static(image,t),static(prior,t-interval_ms*.001) if prior is not None else None)
    p=Policy(model)
    tag=p.gate.new('file-only prediction')
    try:
        a=p.predict(tag,observation,sig)
        return dict(output=a.answer['output'],finish=a.answer['finish'],point=a.point,normalized=parse_xy(a.answer),resolution=[image.shape[1],image.shape[0]],
                    audio_tokens=a.answer['audio_tokens'],image_tokens=observation.anchor.n,temporal_tokens=observation.temporal.n if observation.temporal else 0,
                    decision_ms=a.ms,image_ms=observation.visual_ms,temporal_ms=observation.joint_ms)
    finally:p.gate.cancel('never execute a file proposal')
def main():
    options=argparse.ArgumentParser(description=__doc__)
    options.add_argument('--wav',type=Path,required=True)
    options.add_argument('--mode',choices=['direct','varied','word','free'],default='direct')
    options.add_argument('--image',type=Path,help='Current screenshot. Omit for acoustic projection only.')
    options.add_argument('--previous',type=Path,help='Earlier screenshot of the same size')
    options.add_argument('--interval-ms',type=float,default=67.)
    options.add_argument('--vectors',type=Path,help='Optional new .npy file to save the raw N x 2048 vectors')
    options.add_argument('--device',default='cuda:0',help='Acoustic device: cpu or cuda:0. Image inference still requires both GPUs.')
    args=options.parse_args()
    if args.previous and not args.image:options.error('--previous requires --image')
    if args.vectors and (args.vectors.suffix!='.npy' or args.vectors.exists()):options.error('--vectors must be a new .npy file')
    wav=read(args.wav)
    def audio():
        front=Frontend(args.device,(args.mode,))
        sig=encode_audio(front,wav,args.mode)
        features=dict(mode=args.mode,diagnostic=sig.preview,disposition=sig.decision,metrics=sig.detail,executed=False)
        if sig.part is not None:
            a=np.frombuffer(sig.part.payload,offset=20,dtype='<f4').reshape(-1,2048)
            features['embedding_shape']=a.shape
            if args.vectors:
                with args.vectors.open('xb') as f:np.save(f,a,allow_pickle=False)
        return sig,features
    if not args.image:
        _,res=audio()
    else:
        img=image_file(args.image)
        prev=image_file(args.previous) if args.previous else None
        from livecu.engine import engines
        with engines('offline') as (q,v):
            sig,res=audio()
            res['prediction']=batch_predict(q,v,sig,img,prev,args.interval_ms)
    print(json.dumps(res,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=='__main__':main()
