"""SenseVoiceSmall multilingual CTC fallback. Audio is never turned into prompt text.
The head is an ASR model. Its sparse posteriors are projected onto Qwen4's table.
A diagnostic top path is computed separately for the UI, interruption and negative gates.
"""
from .pcm import *
import re
class Sense:
    def __init__(self,lang='zh',threads=5,*,captions_only=False):
        import onnxruntime as ort
        import kaldi_native_fbank as knf
        self.knf=knf
        self.captions_only=captions_only
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=threads
        opts.inter_op_num_threads=1
        opts.add_session_config_entry('session.intra_op.allow_spinning','0')
        opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.s=ort.InferenceSession(str(ROOT/'models/sensevoice-small.int8.onnx'),opts,providers=['CPUExecutionProvider'])
        md=self.s.get_modelmeta().custom_metadata_map
        assert md['model_type']=='sense_voice_ctc' and md['lfr_window_size']=='7' and md['lfr_window_shift']=='6'
        self.neg=np.fromstring(md['neg_mean'],np.float32,sep=',')
        self.inv=np.fromstring(md['inv_stddev'],np.float32,sep=',')
        self.lang=np.array([int(md['lang_'+lang])],np.int32)
        self.itn=np.array([int(md['without_itn'])],np.int32)
        self.opt=knf.FbankOptions()
        self.opt.frame_opts.dither=0.
        self.opt.frame_opts.window_type='hamming'
        self.opt.frame_opts.snip_edges=True
        self.opt.mel_opts.num_bins=80
        self.pieces=[s.rsplit(' ',1)[0].replace('▁',' ') for s in (ROOT/'models/sense-tokens.txt').read_text('utf8').splitlines()]
        if captions_only:
            # Same valid CTC inventory as scripts/posterior_bank.py. The mic
            # check does not require a Qwen profile, tower or projection bank.
            if len(self.pieces)!=25055:raise ValueError('SenseVoice vocabulary mismatch')
            self.lens=np.zeros(len(self.pieces),'i4')
            self.lens[3:24884]=1
            return
        with np.load(ROOT/'models/posterior.npz') as a:
            self.bank=a['bank']
            self.codes=a['codes']
            self.lens=a['lens']
    def logits(self,pcm):
        x=np.asarray(pcm,dtype='f4')
        if x.ndim!=1 or len(x)>RATE*15 or not np.all(np.isfinite(x)):raise ValueError('Invalid PCM for SenseVoiceSmall')
        if len(x)<1600:x=np.pad(x,(0,1600-len(x)))
        f=self.knf.OnlineFbank(self.opt)
        f.accept_waveform(RATE,(x*32768).tolist())
        f.input_finished()
        n=f.num_frames_ready
        mel=np.stack([f.get_frame(k) for k in range(n)])
        idx=(np.arange(0,n,6)[:,None]+np.arange(-3,4)).clip(0,n-1)
        lfr=mel[idx].reshape(1,-1,560)
        inp=(lfr+self.neg)*self.inv
        return self.s.run(['logits'],dict(x=inp,x_length=np.array([len(idx)],np.int32),language=self.lang,text_norm=self.itn))[0][0]
    def _path(self,logits):
        # The first four frames are auxiliary language/emotion/event/normalization tags.
        a=logits[4:]
        best=a.argmax(axis=1)
        onset=np.flatnonzero((best!=np.r_[-1,best[:-1]])&(self.lens[best]>0))
        return a,best,onset

    def short_stop(self,pcm,lattice):
        """Rescore a possible standalone veto, never add an action.

        The 60 ms LFR step makes a very quiet first syllable sensitive to
        alignment. Only allow a stop already supported by the first pass,
        then require agreement from two other offsets into the same audio.
        """
        if not 1<=len(lattice)<=5 or len(pcm)>RATE*2.4:
            return None
        from .intent import compact, veto_readings
        options=set(veto_readings(lattice,whole=True))
        if not options:
            return None
        votes={}
        for ms in (20,40,10,30,50):
            shifted=np.pad(pcm,(ms*RATE//1000,0))
            _,text,scores,_=self.project(self.logits(shifted))
            name=compact(text)
            if name not in options or not scores:
                continue
            confidence=float(np.mean(scores))
            if confidence<.60:
                continue
            if name in votes and max(confidence,votes[name])>=.65:
                return text
            votes[name]=confidence
        return None

    def project(self,logits,temp=1.15,topk=8,lattice=None):
        a,best,onset=self._path(logits)
        rows=[];scores=[];times=[]
        for i in onset:
            leader=best[i]
            # Use the strongest frame in the CTC run, without double-counting repeated units.
            end=i+1
            while end<len(best) and best[end]==leader:end+=1
            k=i+a[i:end,leader].argmax()
            s=a[k]/temp
            cand=np.argpartition(-s,topk)[:topk]
            if lattice is not None:
                # Expose alternate emissions and their acoustic costs to the
                # optional wordpiece adapter, never to desktop action code.
                choices=[(self.pieces[int(j)],float(a[k,leader]-a[k,j]))
                         for j in cand if self.lens[j] and j!=leader]
                lattice.append((self.pieces[int(leader)],sorted(choices,key=lambda pair:pair[1])))
            scores.append(float(1/np.exp(s-s[leader]).sum()))
            if self.captions_only:continue
            voters=cand[self.lens[cand]==self.lens[leader]]
            weight=np.exp(s[voters]-s[leader])
            weight/=weight.sum()
            block=self.bank[self.codes[voters,:self.lens[leader]]].astype('f4')
            vect=np.einsum('i,ijk->jk',weight,block)
            rows.extend(vect)
            times.extend([round(k*.060,3)]*len(vect))
        # This string is not passed to the conditioning path.
        preview=''.join(self.pieces[int(j)] for j in best[onset]).strip()
        return np.array(rows,'f4').reshape(-1,2048),preview,scores,times
