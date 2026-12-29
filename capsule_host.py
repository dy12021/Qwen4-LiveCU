"""Local stdio bridge for the optional desktop capsule. All actions use App and its Controller."""

import base64
import io
import json
import math
import os
import queue
import secrets
import sys
import threading
import time

from PIL import Image
import cv2
from app import App, BASE, MODES, RED, TEAL, Window, gui, pid, tk, visible, input_hint, heard_label
from livecu.detail import Enlarged

# These are local example filenames, never user-controlled paths.
SAMPLES = {
    'find': '查找下一个',
    'repeat': '再点一次',
    'count': '计数',
    'replace': '替换',
    'all': '全部替换',
    'reset': '重置',
    'correction': '改口为计数',
    'stop': '查找前叫停',
    'retract': '替换前叫停',
}
COMMANDS = {
    'sync',
    'list',
    'connect',
    'desktop',
    'practice',
    'disconnect',
    'mode',
    'detail',
    'say',
    'sample',
    'microphone',
    'inputs',
    'input',
    'approve',
    'deny',
    'stop',
    'clear',
    'console',
    'wav',
    'park',
    'expanded',
    'quit',
}


def encode_picture(frame, point=None):
    h, w = frame.bgr.shape[:2]
    if point is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x, y = point
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError('Invalid preview position')
        x0 = max(0, min(x - 115, w - 230))
        y0 = max(0, min(y - 39, h - 78))
        x1 = min(w, x0 + 230)
        y1 = min(h, y0 + 78)
    view=frame.bgr[y0:y1,x0:x1]
    if point is None and (w>760 or h>342):
        scale=min(760/w,342/h)
        view=cv2.resize(view,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    img=Image.fromarray(cv2.cvtColor(view,cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    if point is None:
        img.save(buf, 'JPEG', quality=79, subsampling=0)
    else:
        img.save(buf, 'PNG', compress_level=2)
    meta = {
        'image': 'data:image/'
        + ('png' if point is not None else 'jpeg')
        + ';base64,'
        + base64.b64encode(buf.getvalue()).decode('ascii')
    }
    if point is not None:
        meta.update(px=(x - x0 + 0.5) / (x1 - x0), py=(y - y0 + 0.5) / (y1 - y0))
    return meta


class Capsule(App):
    """Reuse the same Tk session, model state, microphone, commit checks and stop controls."""

    def __init__(self, root, parent):
        self.host_pid = parent
        self.phase = 'idle'
        self.context = ''
        self.phase_since = time.monotonic()
        self.windows = {}
        self.options_version = 0
        self.review = None
        self.aim = None
        self.stream_key = None
        self.stream_index = 0
        self.stream = None
        self.expanded = True
        self.last_stream = 0.0
        self.last_packet = None
        self.last_sent = 0.0
        self.commands = queue.Queue(maxsize=64)
        self.outbox = queue.Queue(maxsize=1)
        self.broken = threading.Event()
        self.closing = False
        self.turns = 0
        self.activity = []
        self.enlarge = False
        root.withdraw()
        super().__init__(root)
        root.protocol('WM_DELETE_WINDOW', self.hide_console)
        self.samples = {k: v for k, v in SAMPLES.items() if (BASE / 'samples' / (k + '.wav')).is_file()}
        self.r.after(15, self.poll)

    def hide_console(self):
        self.stop()
        self.r.withdraw()
        self.mark('idle')

    def attach(self):
        # App.attach passes this encoder to a single new Controller. Never switch the encoder
        # while a session owns its observation history or an uncommitted proposal.
        vision = self.vision
        if self.enlarge and vision is not None and not getattr(self.want,'desktop',False):
            self.vision = Enlarged(vision)
        try:
            super().attach()
        finally:
            self.vision = vision

    def redraw(self):
        if self.exiting:
            return
        if self.r.state() == 'withdrawn':
            self.r.after(120, self.redraw)
            return
        super().redraw()

    def mark(self, phase, detail=''):
        self.phase, self.context = phase, str(detail)[:128]
        self.phase_since = time.monotonic()

    def say(self, msg, color=TEAL):
        super().say(msg, color)
        if color == RED:
            self.mark('error', msg)

    def record(self, msg, right=''):
        super().record(msg, right)
        self.activity = self.recent[:3]

    def refresh(self):
        # A refresh in the classic console must never offer the capsule itself as a target.
        super().refresh()
        try:
            self.listing = [
                (h, t) for h, t in self.listing if not h or (gui.IsWindow(h) and pid(h) != self.host_pid)
            ]
            self.pick.config(values=[t[:54] for h, t in self.listing])
            idx = next((i for i, (h, _) in enumerate(self.listing) if self.hw == h), None)
            if idx is None:
                self.pick.set('')
            else:
                self.pick.current(idx)
        except Exception:
            self.listing = []
            self.pick.config(values=[])
            self.pick.set('')

    def event(self, e):
        super().event(e)
        k = e['event']
        if k == 'uncover' and self.s and self.s.desktop:
            self.aim=(self.serial,e['tag'],e['screen'])
        elif k == 'onset':
            self.aim=None
            if self.mic or self.playing is not None:
                self.mark('listening')
            else:
                self.mark('planning', '正在定位')
        elif k == 'speech':
            if e['final'] and e['decision'] == 'target':
                self.mark('planning', '正在定位')
            elif not e['final'] and self.mic:
                self.mark('listening')
        elif k == 'tentative' and self.tentative is not None:
            self.mark('planning', '位置暂定，等待说完')
        elif k == 'clicked':
            self.turns += 1
            self.mark('done', self.live_status.cget('text'))
        elif k in ('veto', 'declined'):
            self.mark('done', self.live_status.cget('text'))
        elif k in ('fault', 'blocked'):
            self.mark('error', self.live_status.cget('text'))
        elif k == 'stop' and e.get('reason') == 'expired':
            self.mark('done', '落点已过期，请重新发出指令')
        elif k == 'stop' and e.get('reason') == 'changed':
            self.mark('done', '落点被遮挡或画面已变化，本次没有点击')
        elif k == 'stop' and self.phase != 'error':
            self.mark('idle')

    def enumerate_choices(self):
        self.windows = {}
        for h, p, title in visible():
            if p in (os.getpid(), self.host_pid) or not title.strip():
                continue
            self.windows[secrets.token_hex(8)] = (h, p, title)
            if len(self.windows) >= 100:
                break
        self.options_version += 1

    def forget_choices(self):
        self.windows = {}
        self.options_version += 1

    def candidate(self):
        s = self.s
        if not s or self.preview is None or s.video.error:
            return None
        c = s.proposed
        if (
            not c
            or c.point is None
            or c.tag != self.preview
            or c.partial
            or not s.policy.gate.valid(c.tag)
            or time.perf_counter() - c.ready > 12
            or c.observation.frame.hwnd != s.w.hwnd
            or c.observation.frame.pid != s.w.owner
        ):
            return None
        current = s.video.frame
        if current is not None and current.rect != c.observation.frame.rect:
            self.stop(quiet=True)
            self.say('窗口位置或大小已变化，已取消本次操作。请重新发出指令。', RED)
            return None
        return c

    def update_review(self):
        c = self.candidate()
        if not c:
            self.review = None
            return None
        if not self.review or self.review[0] is not c:
            # The small view is exactly the observation Qwen grounded. The live view is separate.
            image = encode_picture(c.observation.frame, c.point)
            frame=c.observation.frame
            row = dict(
                id=secrets.token_hex(16), xy=list(frame.display(c.point)),
                target=heard_label(str(c.signal.preview),c.signal.detail)[:70], **image
            )
            if c.target:
                row['monitor']=c.target.monitor+1
                row['overview']=encode_picture(frame)['image']
                row['position']=[(c.point[i]+.5)/frame.rect[i+2] for i in (0,1)]
            self.review = (c, self.serial, row)
        return dict(self.review[2], seconds=max(0, math.ceil(12 - (time.perf_counter() - c.ready))))

    def resolve_review(self, value, allow):
        c = self.candidate()
        if (
            not self.review
            or self.review[0] is not c
            or self.review[1] != self.serial
            or self.review[2]['id'] != value
        ):
            return  # A stale confirmation never applies to a newer proposal.
        self.review = None
        if allow:
            self.mark('running', '正在核对窗口')
            self.approve()
        else:
            self.stop()
            self.mark('done', '已取消，本次没有点击')

    def handle(self, msg):
        op = msg.get('op')
        v = msg.get('value')
        if op not in COMMANDS:
            return
        if op == 'quit':
            self.closing = True
            return
        if op == 'sync':
            self.last_packet = None
            return
        if op == 'detail':
            if not self.loading and self.s is None and type(v) is bool:
                self.enlarge = v
            self.last_packet = None
            return
        if op == 'expanded':
            self.expanded = v is True
            if not self.expanded:
                self.forget_choices()
                self.stream = None
                self.stream_key = None
            return
        if op == 'list':
            if self.expanded:
                self.enumerate_choices()
            return
        if op == 'console':
            self.r.deiconify()
            self.r.lift()
            if self.s and self.s.desktop:
                self.desktop_protected=False
                self.protect_console(True)
            return
        if op in ('disconnect', 'park'):
            self.disconnect()
            self.activity = []
            self.forget_choices()
            self.mark('idle')
            if op == 'park':
                self.r.withdraw()
            return
        if op == 'stop':
            self.stop()
            if self.loading:
                self.disconnect()
            self.mark('done', '已停止，待执行动作已撤销')
            return
        if op == 'clear':
            self.clear()
            self.activity = []
            self.mark('idle')
            return
        if op in ('approve', 'deny'):
            self.resolve_review(v, op == 'approve')
            return
        if self.loading:
            return
        if op == 'desktop':
            self.forget_choices()
            self.mark('idle')
            self.activity=[]
            self.connect_desktop()
            return
        if op == 'practice':
            self.forget_choices()
            self.mark('idle')
            self.open_practice()
            return
        if op == 'connect' and isinstance(v, str) and v in self.windows:
            h, p, title = self.windows[v]
            self.forget_choices()
            Window(h, p).check()
            if p in (self.host_pid, os.getpid()) or gui.GetWindowText(h) != title:
                raise ValueError('窗口已变化，请重新选择')
            self.mark('idle')
            self.hw = h
            self.listing = [(0,'整个桌面'),(h, title)]
            self.pick.config(values=['整个桌面',title[:54]])
            self.pick.current(1)
            self.connect_selected()
            return
        if op == 'mode' and v in MODES.values():
            self.mode.set(next(k for k, m in MODES.items() if m == v))
            self.change_mode()
            self.mark('idle')
            return
        if not self.need():
            return
        if op == 'inputs' and self.expanded:
            self.refresh_inputs()
            return
        if op == 'input' and self.expanded and isinstance(v,str) and v.isascii() and v.isdigit() and len(v)<=4:
            self.select_input(int(v))
            return
        if op == 'microphone' and type(v) is bool and v != bool(self.mic):
            self.mark('idle')
            self.microphone()
        elif op == 'sample' and isinstance(v, str) and v in self.samples and not self.mic:
            self.mark('listening')
            self.audiofile(BASE / 'samples' / (v + '.wav'))
        elif op == 'say' and isinstance(v, str) and 0 < len(v.strip()) <= 300:
            if self.playing is not None or self.mic:
                return
            self.entry.delete(0, 'end')
            self.entry.insert(0, v.strip())
            self.mark('planning', '正在定位')
            self.text()
        elif op == 'wav' and not self.mic and self.playing is None:
            self.stop(quiet=True)
            self.load_audio()

    def snapshot(self):
        now = time.monotonic()
        s = self.s
        if s and s.video.error:
            moved = 'moved while reading' in str(s.video.error)
            desk = s.desktop
            self.disconnect()
            self.activity = []
            self.say(
                '屏幕已锁定、切换或无法读取。已断开，请重新连接。'
                if desk else '截取画面时窗口发生移动，已断开。请重新选择窗口。'
                if moved
                else '窗口已关闭或无法读取，已断开。请重新选择窗口。',
                RED,
            )
            s = None
        ok = bool(s and not s.video.error)
        active = bool(self.mic)
        playing = self.playing is not None
        review = self.update_review()
        phase = self.phase
        if self.loading:
            phase = 'planning'
        elif review:
            phase = 'review'
        elif s and not ok:
            phase = 'error'
        elif playing and phase in ('idle', 'done'):
            phase = 'listening'
        elif now - self.phase_since > 3.6 and phase in ('done', 'planning', 'running', 'listening'):
            phase = 'idle'
        if phase == 'idle' and active:
            phase = 'listening'
        frame = s.video.frame if ok and self.expanded else None
        if frame is None:
            self.stream = None
            self.stream_key = None
        elif now - self.last_stream >= 0.2 and self.stream_key is not frame:
            self.last_stream = now
            self.stream = encode_picture(frame)['image']
            self.stream_key = frame
            self.stream_index += 1
        stats = s.video.stats if ok else None
        mode = MODES.get(self.mode.get(), 'direct')
        detail = self.context if phase == self.phase else ''
        if self.loading:
            detail = '正在加载双卡模型' if self.want else '加载后保持断开'
        if phase == 'error' and not detail:
            detail = str(self.live_status.cget('text'))
        practice = bool(ok and self.isdemo())
        desktop=bool(ok and s.desktop)
        aim=None
        if desktop and self.aim and self.aim[0]==self.serial and s.policy.gate.valid(self.aim[1]):
            aim=self.aim[2]
        name = (s.w.caption if desktop else '练习文档' if practice else gui.GetWindowText(s.w.hwnd)[:94]) if ok else ''
        seg=s.audio.segmenter if ok else None
        power=round(float(getattr(seg,'meter',min(1.,seg.level*9.))),2) if ok and (active or playing) else 0
        hint=input_hint(seg) if ok and active else ''
        if active and self.mic.interrupted:
            hint='收音中断，请稍停一下再说'
        return dict(
            phase=phase,
            detail=detail,
            loading=self.loading,
            loaded=self.q is not None,
            connected=ok,
            desktop=desktop,
            uncover=aim,
            openingDesktop=bool(self.loading and getattr(self.want,'desktop',False)),
            surface=list(s.w.rect) if desktop else None,
            enlarge=self.enlarge,
            scaled=bool(not desktop and self.enlarge and frame is not None and Enlarged.applies(frame.bgr)),
            attached=bool(s),
            practice=practice,
            automatic=bool(practice and self.auto.get()),
            mic=active,
            playing=playing,
            level=power,
            inputHint=hint,
            inputNames=[d.label[:110] for d in self.devices] if ok and self.expanded else [],
            inputIndex=self.inputs.current() if ok else 0,
            inputName=self.mic.name[:96] if active else '',
            heard=self.heard if ok else '',
            heardFinal=self.heard_final if ok else False,
            speechHint=self.speech_hint if ok else '',
            mode=mode,
            modes=list(MODES.values()),
            samples=self.samples,
            source=name,
            review=review,
            committed=s.policy.done if ok else 0,
            turns=self.turns,
            status=str(self.live_status.cget('text'))[:150],
            history=self.activity,
            tokens=str(self.tokens.cget('text')) if ok else '',
            frames=stats.captures if stats else 0,
            encoded=stats.encoded if stats else 0,
            joint=stats.joint if stats else 0,
            streamId=self.stream_index if self.stream else 0,
            choicesVersion=self.options_version,
            choices=[dict(id=k, title=t[:90]) for k, (_, _, t) in self.windows.items()],
        )

    def poll(self):
        if self.exiting:
            return
        for _ in range(48):
            try:
                msg = self.commands.get_nowait()
            except queue.Empty:
                break
            try:
                self.handle(msg)
            except Exception as e:
                self.problem(e)
            if self.closing:
                break
        if self.closing or self.broken.is_set():
            self.quit()
            return
        try:
            data = self.snapshot()
            now = time.monotonic()
            # Coalesce older samples. Model inference and revocation must never wait for Chromium.
            if (data != self.last_packet or now - self.last_sent > 2.0) and not self.outbox.full():
                if (
                    now - self.last_sent > 0.10
                    or not self.last_packet
                    or any(
                        data[k] != self.last_packet.get(k)
                        for k in (
                            'phase',
                            'review',
                            'connected',
                            'mic',
                            'status',
                            'choicesVersion',
                            'uncover',
                            'turns',
                        )
                    )
                ):
                    self.outbox.put_nowait((data, self.stream))
                    self.last_packet = data
                    self.last_sent = now
        except Exception as e:
            self.disconnect()
            self.problem(e)
        if not self.exiting:
            self.r.after(20, self.poll)


def main():
    if len(sys.argv) != 3 or sys.argv[1] != '--stdio' or not sys.argv[2].isdigit():
        raise SystemExit('Use run-capsule.cmd')
    if 'Q4_TEST_DESKTOP' in os.environ:
        from bench.isolated import require_private
        require_private()
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
    root = tk.Tk()
    ui = Capsule(root, int(sys.argv[2]))

    def receive():
        try:
            for raw in sys.stdin.buffer:
                if len(raw) > 4096:
                    continue
                try:
                    item = json.loads(raw)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(item, dict) or not isinstance(item.get('op'), str):
                    continue
                if item['op'] == 'quit':
                    break
                ui.commands.put_nowait(item)
        except (queue.Full, OSError):
            pass
        finally:
            ui.broken.set()

    def transmit():
        try:
            sent = None
            while True:
                data, image = ui.outbox.get()
                packet = dict(data)
                if data['streamId'] != sent:
                    sent = data['streamId']
                    packet['image'] = image
                output.write(
                    (json.dumps(packet, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf8')
                )
                output.flush()
        except (ValueError, OSError):
            ui.broken.set()

    threading.Thread(target=receive, name='capsule-inbox', daemon=True).start()
    threading.Thread(target=transmit, name='capsule-frames', daemon=True).start()
    try:
        root.mainloop()
    finally:
        if not ui.exiting:
            ui.quit()


if __name__ == '__main__':
    main()
