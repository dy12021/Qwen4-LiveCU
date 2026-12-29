"""CPU regression tests. Never import a hardware driver or open a microphone."""
from pathlib import Path
import sys
import threading
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livecu.intent import acoustic_intent, classify_live, halted, is_repeat, possible_veto
from livecu.listening import Detector, RumbleFilter, SmartSegmenter, ready
from livecu.pcm import FRAME, RATE, ROOT, chunks, extent, read
from livecu.speech import (AsyncSpeech, InputChoice, InputPump, Microphone,
                           PCMInput, Signal, classify_text, input_choices)


def wait_for(fun, seconds=1.5):
    until=time.perf_counter()+seconds
    while time.perf_counter()<until:
        if fun():return
        time.sleep(.006)
    raise AssertionError('timed out')


class GateTests(unittest.TestCase):
    def test_prepare_stream_uses_silence_without_any_session(self):
        from livecu.speech import Frontend
        from unittest.mock import Mock
        front=Frontend.__new__(Frontend)
        front.sense=Mock()
        front.process=Mock()
        front._prepare_stream()
        calls=front.process.call_args_list
        self.assertEqual([c.args[1] for c in calls],['direct','direct'])
        self.assertEqual([len(c.args[0]) for c in calls],[2*RATE,20*FRAME])
        self.assertFalse(any(np.any(c.args[0]) for c in calls))
        self.assertFalse(np.any(front.sense.logits.call_args.args[0]))
        self.assertGreaterEqual(front.startup_ms,0)

    def test_short_stop_needs_original_evidence_and_a_quorum(self):
        from livecu.sense import Sense
        from unittest.mock import Mock
        audio=np.zeros(RATE,'f4')
        raw=[('庭',[('停',.4)]),('底',[('一',.6)]),('下',[])]
        reader=Sense.__new__(Sense)
        reader.logits=Mock(return_value=None)
        def vote(text,score):
            return [],text,[score]*len(text),[]
        accepted=vote('停一下',.74)
        unrelated=vote('点下载',.99)
        reader.project=Mock(side_effect=[accepted,unrelated,accepted])
        self.assertIsNone(reader.short_stop(audio,[('下载',[])]))
        self.assertIsNone(reader.short_stop(audio,[('帮忙',[])]+raw))
        reader.project.assert_not_called()
        self.assertEqual(reader.short_stop(audio,raw),'停一下')
        self.assertEqual(len({len(c.args[0]) for c in reader.logits.call_args_list}),3)
        for results in ([accepted]+[unrelated]*4,[vote('停一下',.61)]*5,[vote('等一下',.99)]*5):
            reader.project=Mock(side_effect=results)
            self.assertIsNone(reader.short_stop(audio,raw))

    def test_verb_waits_for_its_object(self):
        for verb,label in (
                ('请帮我点一下','保存副本'), ('帮我点击','文本框'),
                ('麻烦帮我按一下','下一章节'), ('能不能帮我选中','后面的第二行'),
                ('点一下右边窗口里的','关闭按钮'), ('可以帮我选择','行距'),
                ('麻烦请您帮忙点一下写着','查看原图的按钮'),
                ('请选中','蓝色图标'), ('please click the',' first item')):
            self.assertEqual(classify_live(verb),'incomplete',verb)
            self.assertEqual(classify_live(verb+label),'target',verb+label)
            self.assertNotEqual(classify_live(verb+'先别动'),'target')
        for label in ('请点击取消按钮','点击是的','再按一下','文字，帮我点一下'):
            self.assertEqual(classify_live(label),'target',label)

    def test_hum_reduction_is_causal_and_resets(self):
        t=np.arange(RATE)/RATE
        clean=(.018*np.sin(2*np.pi*86*t)+.006*np.sin(2*np.pi*172*t)).astype('f4')
        hp=RumbleFilter()
        self.assertTrue(all(hp.push(block) is block for block in chunks(clean)))
        for freq in (49.6,50,59.5,60.3):
            hp.reset()
            hum=(.007*np.sin(2*np.pi*freq*t)).astype('f4')
            wet=np.concatenate([hp.push(block) for block in chunks(hum)])
            self.assertTrue(np.isfinite(wet).all())
            self.assertLess(np.std(wet[RATE//2:]),.11*np.std(hum))
            tone=(.014*np.sin(2*np.pi*250*t)).astype('f4')
            restored=np.concatenate([hp.push(block,True) for block in chunks(tone+hum)])
            self.assertAlmostEqual(np.std(restored[RATE//2:])/np.std(tone),1.,delta=.02)
            hp.reset()
            silence=np.zeros(FRAME,'f4')
            self.assertIs(hp.push(silence),silence)
            self.assertEqual(float(silence.sum()),0.)

    def test_isolated_hum_burst_needs_one_more_frame_only(self):
        from unittest.mock import Mock
        vad=Mock(prob=.02)
        vad.push.return_value=True
        now=[]
        seg=SmartSegmenter(lambda t:1,lambda p:None,on_activity=now.append,detector=vad)
        tone=(.006*np.sin(np.arange(RATE)*2*np.pi*60/RATE)).astype('f4')
        quiet=np.zeros(FRAME,'f4')
        burst=np.random.default_rng(609).normal(0,.0015,FRAME).astype('f4')
        for packet in chunks(tone):
            seg.push(packet,0)
        self.assertEqual(seg.rumble.mix,3)
        vad.prob=.20
        seg.push(burst,1)
        self.assertTrue(seg.check_rise)
        self.assertFalse(now)
        vad.prob=.02
        seg.push(quiet,2)
        self.assertFalse(now)
        self.assertFalse(seg.check_rise)
        vad.prob=.2
        seg.push(burst,3)
        vad.push.return_value=False
        seg.push(burst,4)
        self.assertEqual(now,[4])
        vad.push.return_value=True
        vad.prob=.06
        seg.push(quiet,5)
        vad.prob=.61
        seg.push(burst,6)
        self.assertEqual(now,[4,6])
        seg.reset()
        self.assertFalse(seg.check_rise)
        vad.prob=.20
        seg.push(burst,7)
        self.assertEqual(now,[4,6,7])

    def test_weak_one_frame_jump_during_hum(self):
        from unittest.mock import Mock
        times=[]
        def frame(a):return np.tile(np.array([a,-a],'f4'),FRAME//2)
        vad=Mock(prob=.18)
        vad.push.return_value=True
        seg=SmartSegmenter(lambda t:1,lambda p:None,on_activity=times.append,detector=vad)
        seg.rumble=Mock(mix=3)
        seg.rumble.push.side_effect=lambda a,active:a
        seg.noise=.0004
        seg.push(frame(.0006),1)
        self.assertTrue(seg.check_rise)
        self.assertEqual(seg.active,0)
        vad.prob=.03
        seg.push(frame(.0004),2)
        self.assertFalse(times)
        vad.prob=.18
        seg.push(frame(.0006),3)
        seg.push(frame(.0006),4)
        self.assertEqual(times,[4])

    def test_label_vote_requires_speech_at_both_offsets(self):
        from livecu.speech import Frontend, Signal
        from unittest.mock import Mock
        f=Frontend.__new__(Frontend)
        y=np.zeros(16000,'f4')
        seq=[('请',[]),('选',[]),('示',[('是',3.5)])]
        stamp=[.05,.32,.68]
        vote=Signal(object(),'direct','Yes','target',{'domain':.96})
        f.process=Mock(return_value=vote)
        self.assertEqual(f._check_tail(y,seq,stamp),('是',vote.part))
        self.assertEqual(f.process.call_count,3)
        self.assertEqual(len({len(x.args[0]) for x in f.process.call_args_list}),3)
        f.process=Mock(side_effect=[vote,Signal(object(),'direct','No','target',{'domain':.98})])
        self.assertEqual(f._check_tail(y,seq,stamp),('',None))
        f.process=Mock(side_effect=[vote,Signal(None,'direct','Stop','stop'),Signal(None,'direct','Other','other')])
        self.assertEqual(f._check_tail(y,seq,stamp),('',None))
        other=Signal(None,'direct','Other','other')
        f.process=Mock(side_effect=[vote,other,other,other])
        self.assertIsNone(f._check_tail(y,seq,stamp))
        f.process=Mock(side_effect=[vote,other,other,vote])
        self.assertEqual(f._check_tail(y,seq,stamp),('是',vote.part))
        self.assertEqual(f.process.call_count,4)
        f.process=Mock(return_value=Signal(object(),'direct','Yes','target',{'domain':.4}))
        self.assertIsNone(f._check_tail(y,seq,stamp))
        f.process=Mock(return_value=vote)
        weak=[('请',[]),('选',[]),('示',[('是',6.)])]
        class Check:
            def logits(self,x):return x
            def project(self,x,lattice):lattice.append(('别',self.alts))
        f.sense=Check()
        f.sense.alts=[('是',1.8)]
        self.assertIsNone(f._check_tail(y,weak,stamp))
        f.sense.alts=[('是',.7)]
        self.assertEqual(f._check_tail(y,weak,stamp),('是',vote.part))
        ends=seq+[('按',[]),('钮',[])]
        self.assertEqual(f._check_tail(y,ends,stamp+[.83,.95]),('是',vote.part))
        self.assertIsNone(f._check_tail(y,ends,stamp))
        f.process=Mock(side_effect=AssertionError('ambiguous label'))
        for s in [('四',[('是',1.)]),('是',[('否',3.)]),('市',[('是',8.)])]:
            self.assertIsNone(f._check_tail(y,seq[:-1]+[s],stamp))
        self.assertIsNone(f._check_tail(y,[('你',[]),('说',[]),seq[-1]],stamp))

    def test_tail_vote_respects_the_spoken_side(self):
        from livecu.speech import Frontend, Signal
        from unittest.mock import Mock
        obj=Frontend.__new__(Frontend)
        y=np.zeros(24000,'f4')
        seq=[(s,[]) for s in '单击右侧提示框的']+[('走',[('否',1.3)])]
        ts=[i*.13 for i in range(len(seq))]
        ok=Signal(object(),'direct','No','target',{'domain':.97})
        side=Signal(object(),'direct','rightNo','target',{'domain':.95})
        missing=Signal(None,'direct','Other','other')
        obj.process=Mock(side_effect=[ok,missing,missing,side])
        self.assertEqual(obj._check_tail(y,seq,ts),('否',ok.part))
        obj.process=Mock(return_value=side)
        self.assertIsNone(obj._check_tail(y,seq,ts))
        seq[2]=('左',[])
        self.assertEqual(obj._check_tail(y,seq,ts),('',None))

    def test_long_label_only_augments_a_positive_explicit_request(self):
        from livecu.speech import Frontend, Signal
        from unittest.mock import Mock
        obj=Frontend.__new__(Frontend)
        y=np.zeros(28000,'f4')
        def example(text):
            return obj._confirm_name(y,[(s,[]) for s in text],[i*.12 for i in range(len(text))],'Close')
        ok=Signal(object(),'direct','Close','target',{'domain':.96})
        low=Signal(object(),'direct','Close','target',{'domain':.65})
        obj.process=Mock(return_value=ok)
        self.assertEqual(example('帮我点击左侧弹窗的关闭按钮'),('',ok.part))
        self.assertEqual(len({len(x.args[0]) for x in obj.process.call_args_list}),2)
        obj.process=Mock(side_effect=[ok,low])
        self.assertIsNone(example('麻烦请单击关闭'))
        obj.process=Mock(side_effect=AssertionError('not a clear name'))
        for prompt in ['关闭','不要点击关闭','先等一等别点击关闭','他在说关闭','帮我点击关比']:
            self.assertIsNone(example(prompt))

    def test_only_remove_politeness_after_exact_name_confirmation(self):
        from livecu.speech import plain_label
        for words in ('能不能帮我单击查找下一个','请点击查找下一个按钮','麻烦你帮我选中查找下一个'):
            self.assertTrue(plain_label(words,'Find Next'))
        for words in ('麻烦帮我单机查找下一个','别单击查找下一个','选中最右边的查找下一个',
                      '请点击左边窗口的查找下一个','不对改成单击查找下一个','他让我点击查找下一个',
                      '再点一下查找下一个','点击查找下一个两次'):
            self.assertFalse(plain_label(words,'Find Next'))

    def test_who_is_being_asked_to_click(self):
        for phrase in ('同时让我点击发送给全部人','后台提示我先点一下退出',
                       '组长通知我们下午四点点击开始','叫我重新选中刚才的项目',
                       '页面要求我执行重置','你让我选中本地文件'):
            self.assertNotEqual(classify_live(phrase),'target',phrase)
        for phrase in ('麻烦帮我点击发送给全部人','我想让你选中本地文件',
                       '帮我把右边的窗口关掉','帮我点选中项目'):
            self.assertEqual(classify_live(phrase),'target',phrase)

    def test_contrast_cues(self):
        from scripts.voice_samples import CONTRAST
        for label,text in CONTRAST:
            self.assertEqual(classify_live(text)=='target',label not in ('stop','other'),text)

    def test_acoustic_withdrawal_alternatives(self):
        stem=[(ch,[]) for ch in '点一下下载']
        self.assertTrue(possible_veto(stem+[('等',[]),('惠',[('会',1.8)]),('儿',[])]))
        self.assertTrue(possible_veto(stem+[('节',[('别',.8)]),('奏',[('动',1.9)])]))
        self.assertFalse(possible_veto(stem+[('节',[('别',2.)]),('奏',[('动',2.1)])]))
        self.assertFalse(possible_veto(stem))
        self.assertFalse(possible_veto([('请',[('停',4.1)]),('下',[]),('载',[])]))

    def test_revised_request_with_veto(self):
        def intent(text, alternatives=None):
            return acoustic_intent(text,[(s,(alternatives or {}).get(s,[])) for s in text])[0]
        self.assertEqual(intent('查找下一个算了选计数吧'),'target')
        self.assertEqual(intent('点保存算了'),'stop')
        self.assertNotEqual(intent('点保存算了改成提交等惠儿',{'惠':[('会',1.)]}),'target')
        self.assertNotEqual(intent('点保存算了改成提交先别点'),'target')
        self.assertNotEqual(intent('点保存算了我再想想'),'target')
        self.assertNotEqual(intent('打开方式上面写着保存两个字'),'target')
        self.assertNotEqual(intent('选择范围里写着全选'),'target')
        self.assertEqual(intent('点一下右下角写着下一章节的那个按钮'),'target')

    def test_acoustic_verb_requires_explicit_request(self):
        def hear(text, cost):
            return acoustic_intent(text,[(s,[('击',cost)] if s=='机' else []) for s in text])
        self.assertEqual(hear('请帮我单机查找下一个',.16),('target','单击'))
        self.assertNotEqual(hear('请帮我单机查找下一个',3.)[0],'target')
        for t in ('单机游戏','请帮我单机模式','她说请帮我单机下载','请帮我单机下载先别动','单机播放'):
            self.assertNotEqual(hear(t,.16)[0],'target',t)

    def test_quotation_and_intent(self):
        for t in ('他说请你按一下下一步','请念出这句话，点击确定','回头再点击一下发送',
                  '我要明天再点击下载','请复述点击确认','按钮上写着点击关闭','别人说点这里就能继续'):
            self.assertNotEqual(classify_live(t),'target',t)
        for t in ('点一下写着重新开始的那个按钮','咱们先点左边的查看差异吧','呃，选第二项'):
            self.assertEqual(classify_live(t),'target',t)

    def test_withdrawals(self):
        for t in ('停一下','停下','先等一下','别按了','别帮我点','先别点那个','等会儿再说',
                  '查找下一个，算了，不弄了','刚才说的取消操作','我没让你点确定',
                  '点下载，停一下','取消','不要按右边的按钮','不对，还是不要按了','能不能别按',
                  '这个别点了','算了，别管了','点保存，然后不要点确定','点一下确定，等等',
                  '别帮我点击保存','我没说完，先别点','别给我按提交','别替我选择那个'):
            self.assertNotEqual(classify_live(t),'target',t)
        for t in ('停一下','停下','等一下','别点','查找下一个停一下'):
            self.assertEqual(classify_text(t),'stop',t)

    def test_requests(self):
        for t in ('点一下查找下一个','能不能帮我按一下确定','麻烦你单击导出按钮',
                  '可以帮我选中右边的是吗','点击取消按钮','请把左侧面板关掉',
                  '请帮我打开设置','点一下面板里的说明书','麻烦把左边的替换按一下',
                  '你可不可以帮我点一下蓝色的按钮','查找下一个，不对，改成全部替换',
                  '看到搜索按钮了吗，点它','菜单按钮在哪儿，帮我点下','点击保存，说错了，按另存为',
                  '把鼠标移到查找框上然后点一下','格式','透明度','字体颜色'):
            self.assertEqual(classify_live(t),'target',t)
        for t in ('再点一次','再按一下','再来一遍','刚才那个'):
            self.assertTrue(is_repeat(t),t)

    def test_discussion(self):
        for t in ('你好','我在说话','你知道替换在哪里吗','这个按钮该怎么用',
                  '我刚才点了导出，它没反应','昨天我按过这个按钮','救命','我觉得有点冷',
                  '这是一个普通句子','这个按钮是什么意思','点一下','我没有让你点确认','等一等',
                  '刚刚按了这个键','天气预报说明天有雨','麻烦帮我','别操作','不想关',
                  '教我点击那个按钮','我说的是点击下载','有人按过关闭吗','举个例子，点击确认'):
            self.assertNotEqual(classify_live(t),'target',t)

    def test_stereo_cancellation(self):
        for rate in (16000,44100,48000,96000):
            tone=np.rint(np.sin(2*np.pi*265*np.arange(rate)/rate)*9800).astype('<i2')
            for right in (-tone,tone,np.zeros_like(tone)):
                driver=PCMInput(rate,2)
                pcm=np.stack([tone,right],axis=1).astype('<i2')
                blocks=[b for i in range(0,len(pcm),503) for b in driver.blocks(pcm[i:i+503].tobytes())]
                self.assertIn(len(blocks),(49,50))
                self.assertGreater(np.std(np.concatenate(blocks)),.17)


class Probe:
    def __init__(self):
        self.received=[]
        self.resets=0
    def push(self,frame,when):
        self.received.append((threading.get_ident(),float(frame.std()),when))
    def reset(self):self.resets+=1


class PumpTests(unittest.TestCase):
    def test_buffer_overrun_discards_tail(self):
        voice=np.tile(np.array([-12500,12500],'<i2'),FRAME//2).tobytes()
        zero=bytes(2*FRAME)
        seg=Probe()
        errors=[]
        lost=threading.Event()
        pump=InputPump(seg,RATE,1,errors.append,lost.set)
        for _ in range(20):pump.submit(voice,FRAME)
        self.assertTrue(pump.gap.is_set())
        pump.start()
        try:
            self.assertTrue(lost.wait(1))
            wait_for(lambda:pump.muted and not pump.gap.is_set())
            for block in [voice]*6+[zero]*35+[voice]:
                self.assertTrue(pump.submit(block,FRAME))
                time.sleep(.004)
            wait_for(lambda:bool(seg.received))
            self.assertEqual(len(seg.received),1)
            self.assertNotEqual(seg.received[0][0],threading.get_ident())
            self.assertFalse(errors)
        finally:pump.close()
        self.assertFalse(pump.submit(voice,FRAME))
        self.assertFalse(pump.thread.is_alive())

    def test_microphone_stall(self):
        errors=[]
        p=InputPump(Probe(),RATE,1,errors.append,watchdog=.08)
        p.start()
        try:
            wait_for(lambda:bool(errors))
            self.assertTrue(p.closed.is_set())
            self.assertIsInstance(errors[0],IOError)
        finally:p.close()

    def test_driver_errors(self):
        for status,data in [(2,bytes(FRAME*2)),(0,b'x')]:
            errors=[]
            p=InputPump(Probe(),RATE,1,errors.append)
            p.start()
            try:
                p.submit(data,FRAME,status)
                wait_for(lambda:bool(errors))
                self.assertTrue(p.closed.is_set())
            finally:p.close()

    def test_device_selection_without_hardware(self):
        calls=[]
        class Fake:
            def get_device_count(self):return 3
            def get_host_api_info_by_index(self,i):return {'name':'test'}
            def get_device_info_by_index(self,i):
                return dict(index=i,name='input'+str(i),hostApi=2,maxInputChannels=i,defaultSampleRate=48000)
            def get_default_input_device_info(self):return self.get_device_info_by_index(1)
            def open(self,**kw):
                calls.append(kw)
                return self
            def start_stream(self):pass
            def is_active(self):return True
            def stop_stream(self):pass
            def terminate(self):pass
            def close(self):pass
        fake=types.SimpleNamespace(PyAudio=Fake,paInt16=8,paComplete=1,paContinue=0)
        with patch.dict(sys.modules,{'pyaudio':fake}):
            inputs=input_choices()
            self.assertEqual([d.index for d in inputs],[1,2])
            self.assertFalse(calls)
            bad=InputChoice(2,'new device',2,'new')
            with self.assertRaises(RuntimeError):Microphone(Probe(),self.fail,device=bad)
            self.assertFalse(calls)
            seg=Probe()
            m=Microphone(seg,self.fail,device=inputs[1])
            try:
                self.assertEqual(calls[0]['input_device_index'],2)
                self.assertEqual(calls[0]['channels'],2)
                callback=calls[0]['stream_callback']
                tone=(9000*np.sin(2*np.pi*500*np.arange(960)/48000)).astype('<i2')
                block=np.stack((tone,-tone),axis=1).tobytes()
                for _ in range(4):self.assertEqual(callback(block,960,None,0),(None,0))
                wait_for(lambda:len(seg.received)>=3)
                self.assertGreater(min(row[1] for row in seg.received),.15)
            finally:m.close()
            self.assertEqual(callback(block,960,None,0),(None,1))
            mono=Microphone(Probe(),self.fail)
            try:self.assertEqual(calls[-1]['channels'],1)
            finally:mono.close()


@unittest.skipUnless(ready() and (ROOT/'samples/wait.wav').is_file(),'requires local VAD and synthesized examples')
class StreamTests(unittest.TestCase):
    def test_short_context_uses_one_session_and_expires(self):
        seg = SmartSegmenter(lambda t:1,lambda p:None)
        packet = np.zeros(FRAME,'f4')
        self.assertFalse(seg._wake(packet,0.,True))
        self.assertIsNone(seg.probe)
        seg.idle_frames = seg.wake_after
        self.assertFalse(seg._wake(packet,0.,False))
        self.assertIsNone(seg.probe)
        self.assertFalse(seg._wake(packet,0.,True))
        self.assertIsNot(seg.vad,seg.probe)
        self.assertIs(seg.vad.model,seg.probe.model)
        self.assertFalse(np.shares_memory(seg.vad.c,seg.probe.c))
        for _ in range(59):
            self.assertFalse(seg._wake(packet,0.,False))
        self.assertIsNone(seg.probe)
        seg._wake(packet,0.,True)
        seg.reset()
        self.assertEqual(seg.idle_frames,0)
        self.assertIsNone(seg.probe)

    @unittest.skipUnless((ROOT/'data/flow12.json').is_file() and (ROOT/'models/sense-tokens.txt').is_file(),
                         'prepare the synthetic continuous stream first')
    def test_first_phrase_after_extended_silence(self):
        from voice_wake import trial,unpack,waveform,noises
        from voice_test import Captions
        head = Captions()
        seg = SmartSegmenter(lambda t:1,lambda p:None)
        for k in range(2294):
            seg.push(np.zeros(FRAME,'f4'),(k-2293)*.02)
        for i in (8,11):
            packet,meta,lo,hi = waveform(i)
            row = trial(seg,unpack(packet),lo,head)
            self.assertEqual(row['finals'],1)
            self.assertGreaterEqual(row['first_ms'],0)
            self.assertLess(row['onset_ms'],320)
            self.assertNotEqual(row['verdict'],'target')
            if i == 8:
                self.assertEqual(row['verdict'],'stop')
                self.assertEqual(row['heard'],meta['text'])
        for _,kind,i,_,frames,_ in noises():
            if kind == 'band':
                row = trial(seg,frames,0,head)
                self.assertEqual(row['first_ms'],'',i)
                self.assertEqual(row['finals'],0,i)

    @unittest.skipUnless((ROOT/'data/flow12.json').is_file() and (ROOT/'models/sense-tokens.txt').is_file(),
                         'prepare the synthetic continuous stream first')
    def test_quiet_stop_on_startup_with_mains_hum(self):
        from bench.voice_room import synthetic, evaluate
        from voice_test import Captions
        head=Captions()
        signals=list(synthetic('hum'))
        for i in (5,8):
            meta,original=signals[i]
            for delay in (0,20,40,60,100,180,240,440,560):
                with self.subTest(phrase=meta['text'],delay=delay):
                    bed=np.resize(original[:1600],delay*16)
                    row,=evaluate(head,[(meta,np.r_[bed,original])],True)
                    self.assertEqual(row['decisions'],'stop')
                    self.assertEqual(row['heard'],meta['text'])

    @unittest.skipUnless((ROOT/'models/posterior.npz').exists() and
                         (ROOT/'models/sensevoice-small.int8.onnx').exists(),'requires local speech models')
    def test_meter_and_model_same_ctc(self):
        from livecu.sense import Sense
        meter=Sense(captions_only=True,threads=2)
        logits=meter.logits(read(ROOT/'samples/find.wav'))
        opt=[]
        empty,text,scores,_=meter.project(logits,lattice=opt)
        self.assertEqual(len(empty),0)
        self.assertFalse(hasattr(meter,'bank'))
        del meter
        full=Sense(threads=2)
        compare=[]
        values,original,probabilities,_=full.project(logits,lattice=compare)
        self.assertGreater(len(values),0)
        self.assertTrue(original)
        self.assertEqual((text,scores,opt),(original,probabilities,compare))

    def test_state_and_resampling(self):
        v=Detector()
        x=read(ROOT/'samples/find.wav')
        def trace():
            probs=[]
            for a in chunks(x):
                if v.push(a,float(np.abs(a).max())):probs.append(v.prob)
            return probs
        a=trace();v.reset()
        self.assertGreater(max(a),.90)
        self.assertEqual(a,trace())

    def test_idle_warning_requires_sustained_silence(self):
        from livecu.pcm import trim
        seg=SmartSegmenter(lambda t:1,lambda p:None)
        silence=np.zeros(FRAME,'f4')
        for _ in range(160):seg.push(silence)
        self.assertEqual(seg.status,'silent')
        for a in chunks(trim(read(ROOT/'samples/wait.wav'))):seg.push(a)
        for _ in range(75):seg.push(silence)
        self.assertIsNone(seg.tag)
        self.assertEqual(seg.status,'idle')
        for _ in range(90):seg.push(silence)
        self.assertEqual(seg.status,'silent')

    def test_stationary_background_and_quiet_interrupt(self):
        from livecu.pcm import trim
        rng = np.random.default_rng(1712)
        for db, background in [(-32,.00035),(-20,.003),(-40,.00035),(0,.005)]:
            for sample in ('longfind', 'wait'):
                x = trim(read(ROOT/f'samples/{sample}.wav'),120,90)
                y = np.pad(x*10**(db/20), (0,2*RATE))
                y += rng.normal(0,background,len(y)).astype('f4')
                events=[];veto=[]
                def emit(p):
                    if p.stable:seg.feedback(p,'target')
                    if p.final:events.append(p)
                seg=SmartSegmenter(lambda t:1,emit,on_activity=lambda t:veto.append(t) if events else None)
                for i,a in enumerate(chunks(y)):seg.push(a,(i+1)*.02)
                self.assertEqual(len(events),1,(db,sample))
                self.assertFalse(events[0].reason,(db,sample))
                self.assertFalse(veto,(db,sample))
                self.assertIsNone(seg.tag)

    def test_recovery_in_a_room_with_background_noise(self):
        seg=SmartSegmenter(lambda t:1,lambda p:None)
        errors=[];lost=threading.Event()
        pump=InputPump(seg,RATE,1,errors.append,lost.set)
        rng=np.random.default_rng(171)
        try:
            pump.start()
            pump.submit(b'',FRAME,1)
            self.assertTrue(lost.wait(1))
            wait_for(lambda:pump.muted and not pump.gap.is_set())
            for _ in range(65):
                pump.submit(rng.normal(0,210,FRAME).astype('<i2').tobytes(),FRAME)
                time.sleep(.005)
            wait_for(lambda:not pump.muted)
            self.assertFalse(errors)
            self.assertIsNone(seg.tag)
        finally:pump.close()

    def test_low_level_retraction(self):
        left=read(ROOT/'samples/find.wav')
        right=read(ROOT/'samples/wait.wav')
        for ms in (140,360,560,620):
            for gain in (1.,.01):
                x=np.concatenate((left[:extent(left)[1]],np.zeros(ms*16,'f4'),right[extent(right)[0]:]))
                starts=[];events=[]
                def onset(t):starts.append(t);return len(starts)
                def accept(p):
                    events.append(p)
                    if p.stable:seg.feedback(p,'target')
                seg=SmartSegmenter(onset,accept,on_resume=onset)
                for j,a in enumerate(chunks(np.pad(x*gain,(0,(seg.tail+4)*FRAME)))):
                    seg.push(a,.02*(j+1))
                finals=[p for p in events if p.final]
                self.assertEqual(len(finals),1,(gain,ms))
                self.assertFalse(finals[0].reason)
                self.assertIs(finals[0].samples,[p for p in events if p.stable][-1].samples)
                self.assertGreater(finals[0].ms,len(x)/RATE*1000-280)
                self.assertGreaterEqual(len(starts),2)

    def test_overlong_cannot_grant(self):
        x=read(ROOT/'samples/longfind.wav')
        events=[]
        seg=SmartSegmenter(lambda _:1,events.append,max_ms=620)
        for a in chunks(np.pad(x,(0,2*RATE))):seg.push(a)
        self.assertEqual([p.reason for p in events if p.final],['too long'])

    def test_silence_and_noise(self):
        rng=np.random.default_rng(156)
        t=np.arange(4*RATE)/RATE
        for signal in (np.zeros_like(t),rng.normal(0,.001,len(t)),rng.normal(0,.03,len(t)),
                       np.sin(t*2*np.pi*50)*.012):
            events=[]
            seg=SmartSegmenter(lambda _:1,events.append)
            for a in chunks(np.pad(signal.astype('f4'),(0,2*RATE))):seg.push(a)
            self.assertFalse([p for p in events if p.final and not p.reason])

    def test_new_stream_discards_old_result(self):
        sent=[];release=threading.Event();working=threading.Event()
        class Fake:
            def prefix(self,pcm,mode):
                working.set()
                release.wait(1)
                return Signal(None,mode,'old','other')
            process=prefix
        worker=AsyncSpeech(Fake(),'smart',lambda t:1,lambda p,s,t:sent.append(s.preview),self.fail)
        try:
            for a in chunks(read(ROOT/'samples/find.wav')):worker.segmenter.push(a)
            self.assertTrue(working.wait(1))
            worker.select('smart')
            release.set()
            time.sleep(.15)
            self.assertFalse(sent)
        finally:release.set();worker.close()


if __name__=='__main__':unittest.main(verbosity=2)
