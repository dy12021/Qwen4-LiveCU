"""Streaming speech detector, adaptive endpoint and utterance gain for the local mic.

The VAD runs on a CPU worker, never in PortAudio's callback. Each stream owns its
own recurrent state and 64-sample context. It shares no audio across sessions.
"""
from collections import deque
from functools import lru_cache
import hashlib
from importlib.util import find_spec
from pathlib import Path
import time

import numpy as np

from .pcm import FRAME, RATE, ROOT, trim

VAD_FILE = 'silero_vad_v6.onnx'
VAD_SHA256 = '4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2'


def vad_path():
    candidates = [ROOT / 'models' / VAD_FILE]
    spec = find_spec('faster_whisper')
    if spec and spec.origin:
        candidates.append(Path(spec.origin).parent / 'assets' / VAD_FILE)
    for path in candidates:
        if path.is_file() and path.stat().st_size == 1245151:
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() == VAD_SHA256:
                    return path


def ready():
    return bool(find_spec('onnxruntime') and vad_path())


def smart_ready():
    """Keep the base install usable when optional ASR dependencies are missing."""
    import os
    gguf = Path(os.environ.get('LOCALAPPDATA', '')) / 'Strata/install/third_party/llama.cpp/gguf-py/gguf'
    return bool(ready() and all(find_spec(name) for name in ('kaldi_native_fbank', 'yaml', 'tqdm'))
                and (gguf.is_dir() or find_spec('gguf')))


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort
    path = vad_path()
    if not path:
        raise RuntimeError('缺少已校验的本地语音检测器，请运行 python scripts/resources.py vad')
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    opt.add_session_config_entry('session.intra_op.allow_spinning', '0')
    return ort.InferenceSession(str(path), opt, providers=['CPUExecutionProvider'])


class Detector:
    def __init__(self):
        self.model = _session()
        self.reset()

    def reset(self):
        self.h = np.zeros((1, 1, 128), 'f4')
        self.c = np.zeros_like(self.h)
        self.left = np.zeros(64, 'f4')
        self.buf = np.empty(0, 'f4')
        self.prob = 0.
        self.peak = .003

    def push(self, x, peak):
        # Bounded, slowly releasing gain here is for detection only. The audio
        # encoder receives a single gain for the entire original utterance.
        self.peak = max(peak, self.peak * .94)
        gain = np.clip(.18 / max(.002, self.peak), 1., 64.)
        self.buf = np.concatenate((self.buf, x * np.float32(gain)))
        if len(self.buf) < 512:
            return False
        block = np.concatenate((self.left, self.buf[:512]))[None, :]
        self.left = block[0, -64:].copy()
        self.buf = self.buf[512:].copy()
        y, self.h, self.c = self.model.run(None, dict(input=block, h=self.h, c=self.c))
        self.prob = float(y.flat[0])
        if not np.isfinite(self.prob):
            raise ValueError('Invalid speech probability')
        return True


def condition(x):
    """Restore quiet speech, with a bounded peak and no gain pumping between words."""
    if not len(x):
        return x
    x = np.asarray(x, dtype='f4')
    peak = float(np.max(np.abs(x)))
    if peak < .0001:
        return np.zeros_like(x)
    # Isolated clicks should not suppress an otherwise quiet sentence.
    robust = float(np.percentile(np.abs(x), 99.6))
    gain = max(1., min(80., .29 / max(.0001, robust)))
    return np.clip(x * np.float32(gain), -.995, .995)


def input_hint(seg):
    state = getattr(seg, 'status', '')
    return {
        'clip': '声音过大，请稍离麦克风',
        'weak': '声音较轻，正在自动增益',
        'noisy': '环境较响，请靠近麦克风',
        'masked': '人声接近底噪，请靠近麦克风',
        'silent': '暂未收到声音，请检查输入设备',
        'voice': '正在听',
    }.get(state, '')


def _high_pass():
    """First 32 ms of a causal fourth-order Butterworth high pass at 115 Hz."""
    # Design two second-order sections once. Applying their impulse response
    # with np.convolve avoids a Python loop per input sample or a SciPy install.
    w = 2 * np.pi * 115 / RATE
    c = float(np.cos(w))
    y = np.zeros(512)
    y[0] = 1.
    for angle in (np.pi / 8, 3 * np.pi / 8):
        alpha = float(np.sin(w) * np.cos(angle))
        u = np.convolve(y, [(1 + c) / 2, -1 - c, (1 + c) / 2])[:len(y)]
        b = a = 0.
        for i, sample in enumerate(u):
            b, a = a, (sample + 2 * c * a - (1 - alpha) * b) / (1 + alpha)
            y[i] = a
    # Keep the truncated response exactly DC rejecting.
    y[-32:] -= y.sum() / 32
    return y.astype('f4')


_HP = _high_pass()


class RumbleFilter:
    """Filter sustained mains hum. Pass other audio through unchanged."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.raw = np.zeros(RATE // 10, 'f4')
        self.strong = self.hold = self.mix = 0
        self.residual = None

    def push(self, a, active=False):
        self.raw[:-FRAME] = self.raw[FRAME:]
        self.raw[-FRAME:] = a
        # Energy in the 50 and 60 Hz bins, averaged over 100 ms. DC is separate.
        power = np.square(np.abs(np.fft.rfft(self.raw)[1:]))
        low = float(power[4:6].sum())
        # Require a substantial (> -63 dBFS) and dominant component.
        large = low > .5 * (.0007 * len(self.raw))**2 and low > .65 * power.sum()
        self.strong = min(6, self.strong + 1) if large else 0
        # Hold 2.5 s through a lull. Do not change back in mid-sentence.
        self.hold = 125 if self.strong >= 6 or (active and self.hold) else max(0, self.hold - 1)
        prev = self.mix
        self.mix = min(3, self.mix + 1) if self.hold else max(0, self.mix - 1)
        if not (self.mix or prev or self.strong):
            self.residual = None
            return a
        y = np.convolve(self.raw[-(len(_HP) + FRAME - 1):], _HP, mode='valid')
        if not prev and self.strong:
            level = max(.000025, float(y.std()))
            self.residual = min(self.residual or level, level)
            if not self.mix:
                return a
        if prev == self.mix:
            return y
        fade = np.linspace(prev / 3, self.mix / 3, FRAME, endpoint=False, dtype='f4')
        return a + fade * (y - a)


_WINDOW = np.hanning(FRAME).astype('f4')


class SmartSegmenter:
    """20 ms packets. Guess early, keep the original audio across a correction.

    A stable prefix can precompute the entire Qwen decision but has no permit.
    Keep the 660 ms correction window for proposals. A stop can close sooner.
    Hold open unfinished speech and invalidate the old tag as soon as speech
    resumes. The feature thread only writes a (prefix, decision) pair.
    """
    wake_after = 250  # Five seconds without a detected utterance.

    def __init__(self, on_start, on_prefix, tail_ms=660, every_ms=280, max_ms=7400,
                 on_activity=None, on_resume=None, detector=None, room_filter=True):
        self.start = on_start
        self.put = on_prefix
        self.on_activity = on_activity
        self.on_resume = on_resume
        self.vad = detector if detector is not None else Detector()
        self.rumble = RumbleFilter() if room_filter else None
        self.minimum = max(33, round(tail_ms / 20))
        self.tail = max(self.minimum, 54)
        self.stride = max(8, round(every_ms / 20))
        self.max = min(380, max(20, round(max_ms / 20)))
        self.reset()

    def _clear(self):
        self.pre = deque(maxlen=16)
        self.idle_frames = 0
        self.probe = None
        self.room = deque(maxlen=7)
        self.unvoiced = 0
        self.frames = []
        self.tag = self.stable = self.result = None
        self.quiet = self.voiced = self.hot = self.active = 0
        self.check_rise = False
        self.next = self.stride
        self.over = False
        self.loud = 0.
        self.caution = 0
        self.last = self.began = 0.

    def reset(self):
        self._clear()
        self.vad.reset()
        if self.rumble is not None:
            self.rumble.reset()
        self.level = self.meter = self.gain_db = 0.
        self.noise = .00015
        self.bias = 0.
        self.nframes = self.clips = 0
        self.silent_packets = 0
        self.status = 'idle'

    def feedback(self, prefix, decision, preview=None):
        if prefix.stable and not prefix.final and self.stable is prefix:
            if decision == 'stop' and preview is not None:
                from .intent import compact
                # Do not cut apart a negative clause and its self-correction.
                if compact(preview) not in ('停','停一下','停止','停下','stop','等一下','等会儿'):
                    decision = 'incomplete'
            self.result = (prefix, decision)

    def _send(self, now, final=False, stable=False):
        from .speech import Prefix
        reason = 'too long' if self.over else ('too short' if self.voiced < 3 else '')
        if self.stable is not None and final and not reason:
            samples = self.stable.samples
        else:
            samples = condition(np.concatenate(self.frames))
            if stable or final:
                samples = trim(samples, 140, 80)
        p = Prefix(self.tag, self.began, self.last, now, samples, final, reason, stable)
        if stable:
            self.stable = p
        self.put(p)

    def _voiced_rise(self, x):
        """Check a local pitch peak on 40 ms of audio. Reject a step in colored noise."""
        if not self.pre:
            return False
        samples = np.concatenate((self.pre[-1][0], x))
        # Suppress DC and steady rumble before checking roughly 85 to 500 Hz.
        y = samples[4:] - samples[:-4]
        r = np.correlate(y, y, 'full')[len(y) - 1:]
        middle = r[32:189]
        return bool(np.any((middle > .32 * r[0]) & (middle > r[31:188]) & (middle >= r[33:190])))

    def _wake(self, x, peak, energetic):
        """Recheck a rise after several seconds of background on a short context."""
        if self.idle_frames < self.wake_after:
            return False
        if self.probe is None:
            if not energetic or not isinstance(self.vad, Detector):
                return False
            self.probe = Detector()
            self.probe_hot = self.probe_age = 0
            for frame, _ in self.pre:
                self.probe.push(frame, float(np.max(np.abs(frame))))
        self.probe_age += 1
        if self.probe.push(x, peak):
            p = self.probe.prob
            self.probe_hot = self.probe_hot + 1 if p >= .43 else 0
            if self.active >= 2 and (self.probe_hot >= 2 or p >= .76) and self._voiced_rise(x):
                self.vad, self.probe = self.probe, None
                self.unvoiced = 0
                return True
        if self.probe_age >= 60:
            self.probe = None
        return False

    def _end_at(self):
        result = self.result
        if result and result[0] is self.stable:
            if result[1] == 'stop':
                return 14
            if result[1] == 'target':
                return self.minimum
        return self.tail

    def push(self, a, t=None):
        if t is None:
            t = time.perf_counter()
        if a.shape != (FRAME,) or not np.all(np.isfinite(a)):
            raise ValueError('Expected finite 20 ms PCM blocks')
        self.nframes += 1
        clipped = np.count_nonzero(np.abs(a) >= .999) >= 3
        if self.rumble is not None:
            a = self.rumble.push(a, self.tag is not None)
            # On a cold start the room estimate can still be the sound of
            # the mains itself. Rebase it to the residual measured during
            # detection so very quiet consonants survive a filter change.
            if (self.rumble.mix == 1 and self.rumble.hold
                    and self.rumble.residual is not None):
                self.room.clear()
                self.noise = min(self.noise, self.rumble.residual)
        self.bias = .90 * self.bias + .10 * float(a.mean())
        x = a - np.float32(self.bias)
        rms = self.level = float(x.std())
        # Only a sustained loss of input warrants a device warning. A normal
        # pause immediately after a sentence must leave its caption alone.
        self.silent_packets = self.silent_packets + 1 if rms < .00004 else 0
        peak = float(np.max(np.abs(x)))
        self.meter = max(self.meter * .84, min(1., max(0., (20 * np.log10(max(1e-7, rms)) + 76.) / 66.)))
        self.clips = 45 if clipped else max(0, self.clips - 1)
        fresh = self.vad.push(x, peak)
        prob = self.vad.prob
        self.room.append(rms)
        if fresh:
            self.unvoiced = self.unvoiced + 1 if prob < .15 else 0
        # A stream can start just before the first syllable. Keep learning
        # the floor during steady, low-probability regions inside speech.
        if len(self.room)==self.room.maxlen:
            ordered = sorted(self.room)
            floor = ordered[3]
            stationary = floor > .000025 and ordered[-2] < ordered[1] * 1.26
            # After a loud syllable the VAD sometimes still assigns 0.2-0.5
            # to steady background hiss. Only learn this floor on a deep
            # power drop with an unvoiced (flat) spectrum, never on vowels.
            dying = False
            if stationary and self.tag is not None and prob < .58 and floor < self.loud * .16:
                powers = np.square(np.abs(np.fft.rfft(x)[1:])) + 1.e-15
                # When a muted device starts delivering room noise, a low
                # hum can dominate the first two bins despite steady hiss.
                # Only re-estimate a near-zero floor after the vowel ends.
                if (self.idle_frames >= self.wake_after and self.noise < .00008 and
                        self.quiet >= 6 and prob < .30 and powers[:2].sum() > .65 * powers.sum()):
                    powers = powers[2:]
                dying = np.exp(np.log(powers).mean()) > .35 * powers.mean()
            if stationary and (dying or (prob < .12 and (self.tag is None or self.unvoiced >= 2))):
                self.noise = .22 * self.noise + .78 * min(.035, floor)
        energetic = rms > max(.00008, 1.8 * self.noise)
        # A low speech score can revoke permission, never grant it. A single
        # key tap with no speech evidence does not start a new utterance.
        if self.tag is None:
            self.idle_frames += 1
            self.active = self.active + 1 if energetic else 0
            if fresh:
                self.hot = self.hot + 1 if prob >= .43 else 0
            rising = rms > max(.00005, self.noise * 1.20)
            # A phase jump in sustained mains hum can leave a single
            # high-pass transient with a weak speech score. Confirm that
            # one case in the very next packet. Strong speech, the onset
            # detector and the actual voice samples never wait for this.
            tentative = fresh and prob >= .16 and (rising or prob >= .55)
            sustained = self.check_rise and rising
            self.check_rise = bool(tentative and not sustained and self.active <= 1
                                   and prob < .43 and self.rumble is not None and self.rumble.mix == 3)
            if self.on_activity and (sustained or (tentative and not self.check_rise)
                                     or (self.active == 3 and prob >= .045)):
                # A new noise floor after a long pause can resemble the first
                # syllable. Strong speech or a pitch peak still revokes immediately.
                if self.idle_frames < self.wake_after or prob >= .76 or self._voiced_rise(x):
                    self.on_activity(t)
            start = (self.hot >= 2 or prob >= .76) and max([rms] + [r for _, r in self.pre]) >= .00009
            if start and self.idle_frames >= self.wake_after and prob < .76:
                start = self._voiced_rise(x)
            if not start and self._wake(x, peak, energetic):
                prob = self.vad.prob
                start = True
            if not start:
                if prob < .12:
                    self.noise = max(.000025, .96 * self.noise + .04 * min(.018, rms, self.noise * 2.5))
                self.pre.append((x.copy(), rms))
                if self.clips:
                    self.status = 'clip'
                elif self.nframes > 90 and self.noise >= .009:
                    self.status = 'noisy'
                elif self.silent_packets > 150 and self.meter < .03:
                    self.status = 'silent'
                else:
                    self.status = 'idle'
                return
            self.probe = None
            self.tag = self.start(t)
            self.began = self.last = t
            self.frames = [z for z, _ in self.pre]
            self.loud = max([rms] + [r for _, r in self.pre])
            self.voiced = sum(r > max(.00008, self.noise * 1.45) for _, r in self.pre)
            self.next = max(len(self.frames) + 3, self.stride)
            self.pre.clear()
        self.loud = max(rms, .975 * self.loud)
        self.gain_db = round(float(np.clip(20 * np.log10(.10 / max(.0001, self.loud)), 0., 38.)), 1)
        self.status = 'clip' if self.clips else 'weak' if self.gain_db >= 19. else 'voice'
        if (not self.clips and self.noise >= .0007 and self.loud < 4 * self.noise
                and self.quiet < 6 and self.voiced >= 4):
            self.status = 'masked'
        # Neural probability lags the waveform. Use an energy floor for the
        # boundary so that VAD hangover is not added to the correction margin.
        voice = rms > max(.000065, self.noise * (1.2 if prob >= .30 else 1.95), self.loud * .016)
        if (self.rumble is not None and not voice and prob >= .60
                and self.noise >= .0007 and rms >= .93 * self.noise):
            # A quiet vowel can be almost as soft as the background but
            # still has strong spectral peaks. Restrict this second check
            # to ongoing speech and require independent neural evidence.
            powers = np.abs(np.fft.rfft(x * _WINDOW)[1:])**2
            voice = bool(np.max(powers[2:80]) > 15 * powers.mean())
        if voice and (prob >= .12 or (self.quiet < 6 and self.unvoiced < 4)
                      or (rms > max(self.noise * 2.8, .00018) and self.unvoiced < 4)):
            if self.stable is not None and not self.over:
                self.stable = self.result = None
                self.tag = (self.on_resume or self.start)(t)
                self.next = len(self.frames) + 5
            self.last = t
            self.quiet = 0
            self.voiced += 1
        else:
            self.quiet += 1
            # At very low gain the initial consonant of “停” can arrive a
            # few frames before the VAD fires. Postpone the endpoint if
            # there is fresh weak energy near the end of a quiet pause.
            if self.minimum - 5 <= self.quiet <= self.minimum and (
                    rms > max(.000045, self.noise * 1.12) and prob > .035):
                self.caution = self.minimum + 6
        if not self.quiet:
            self.caution = 0
        if len(self.frames) >= self.max and not self.quiet:
            self.over = True
        if not self.over and len(self.frames) < self.max:
            self.frames.append(x.copy())
        if self.quiet >= max(self._end_at(), self.caution):
            self._send(t, final=True)
            self._clear()
            self.status = 'idle'
        elif self.quiet == 6 and self.voiced >= 3 and not self.over:
            self._send(t, stable=True)
        elif not self.quiet and len(self.frames) >= self.next and self.voiced >= 3 and not self.over:
            self.next += self.stride
            self._send(t)

    def finish(self):
        if self.tag is not None:
            self._send(time.perf_counter(), final=True)
        self.reset()
