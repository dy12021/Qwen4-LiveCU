"""Visible Windows desktop. All frame points are relative to the virtual bounding box.

A desktop decision is bound to the pixel, monitor, visible top-level window and actual
hit child. Only after a fresh local comparison AND a one-use approval can it press.
No accessibility names, task descriptions, or window titles enter the model.
"""

import ctypes as ct
from ctypes import wintypes as w
from dataclasses import dataclass
import os
import struct
import threading
import time

import cv2
import numpy as np
import win32api
from .window import Frame, clock, con, gdi, gui, pid, root, user


class DesktopChanged(RuntimeError):
    """A stale scene or an occluded target cannot be reused."""


def inside(rect, point):
    return rect[0] <= point[0] < rect[2] and rect[1] <= point[1] < rect[3]


def desktop_rect(monitors):
    if not monitors:
        raise DesktopChanged('没有可用的显示器。')
    x = min(m[0] for m in monitors)
    y = min(m[1] for m in monitors)
    wdt = max(m[2] for m in monitors) - x
    hgt = max(m[3] for m in monitors) - y
    if min(wdt, hgt) < 16 or wdt * hgt > 40_000_000 or max(wdt, hgt) > 65535:
        raise DesktopChanged('当前显示器组合过大，请改用单窗口模式。')
    return (x, y, wdt, hgt)


def monitor_for(monitors, xy):
    for i, m in enumerate(monitors):
        if inside(m, xy):
            return i
    raise DesktopChanged('目标在两块屏幕之间，没有可点击的画面。')


def input_xy(rect, xy):
    """Map physical pixel centres, including a negative origin, into the 16-bit virtual plane."""
    x, y = xy[0] - rect[0], xy[1] - rect[1]
    if not (0 <= x < rect[2] and 0 <= y < rect[3]):
        raise DesktopChanged('落点超出桌面。')
    return ((2 * x + 1) * 32768 // rect[2], (2 * y + 1) * 32768 // rect[3])


@dataclass(frozen=True)
class Layer:
    hwnd: int
    owner: int
    bounds: tuple


@dataclass(frozen=True)
class Scene:
    monitors: tuple
    layers: tuple

    def at(self, xy):
        return next((v for v in self.layers if inside(v.bounds, xy)), None)


@dataclass(frozen=True)
class Target:
    xy: tuple
    monitor: int
    layer: Layer
    child: int
    owner: int
    bounds: tuple


def same_pixels(a, b, point):
    """Ignore unrelated animations elsewhere, never an edit under or near the pointer."""
    if (
        a.rect != b.rect
        or a.hwnd != b.hwnd
        or a.pid != b.pid
        or not a.scene
        or not b.scene
        or a.scene.monitors != b.scene.monitors
    ):
        return False
    x, y = point
    if not (0 <= x < a.rect[2] and 0 <= y < a.rect[3]):
        return False
    xy = a.display(point)
    if a.scene.at(xy) != b.scene.at(xy) or a.scene.at(xy) is None:
        return False
    x0, y0 = max(0, x - 135), max(0, y - 70)
    box = np.s_[y0 : y + 71, x0 : x + 136]
    mask = np.max(cv2.absdiff(a.bgr[box], b.bgr[box]), axis=2) > 36
    near = mask[max(0, y - y0 - 19) : y - y0 + 20, max(0, x - x0 - 43) : x - x0 + 44]
    core = mask[max(0, y - y0 - 4) : y - y0 + 5, max(0, x - x0 - 4) : x - x0 + 5]
    return (
        not np.any(core)
        and int(near.sum()) <= max(4, int(near.size * 0.005))
        and int(mask.sum()) <= max(8, int(mask.size * 0.010))
    )


# Only a visible, currently active desktop can be captured or receive native input.
user.GetThreadDesktop.argtypes = [w.DWORD]
user.GetThreadDesktop.restype = w.HANDLE
user.OpenInputDesktop.argtypes = [w.DWORD, w.BOOL, w.DWORD]
user.OpenInputDesktop.restype = w.HANDLE
user.CloseDesktop.argtypes = [w.HANDLE]
user.GetUserObjectInformationW.argtypes = [w.HANDLE, ct.c_int, ct.c_void_p, w.DWORD, ct.POINTER(w.DWORD)]
user.GetWindowDisplayAffinity.argtypes = [w.HWND, ct.POINTER(w.DWORD)]
user.SetWindowDisplayAffinity.argtypes = [w.HWND, w.DWORD]
user.GetAsyncKeyState.argtypes = [ct.c_int]
user.GetAsyncKeyState.restype = ct.c_short
user.SetThreadDpiAwarenessContext.argtypes = [w.HANDLE]
user.SetThreadDpiAwarenessContext.restype = w.HANDLE
dwm = ct.WinDLL('dwmapi')
dwm.DwmGetWindowAttribute.argtypes = [w.HWND, w.DWORD, ct.c_void_p, w.DWORD]


def protect(hwnd, enabled):
    """Only the process owning a top-level LiveCU control window can set this."""
    if gui.IsWindow(hwnd) and pid(hwnd) == os.getpid():
        return bool(user.SetWindowDisplayAffinity(hwnd, 0x11 if enabled else 0))
    return False


def _desktop_name(handle):
    buf = ct.create_unicode_buffer(260)
    if not handle or not user.GetUserObjectInformationW(handle, 2, buf, ct.sizeof(buf), None):
        raise DesktopChanged('桌面已锁定或不可用，请解锁后重新连接。')
    return buf.value


def require_interactive():
    if 'Q4_TEST_DESKTOP' in os.environ:
        raise DesktopChanged('测试桌面不能读取或点击系统屏幕。')
    if not user.SetThreadDpiAwarenessContext(ct.c_void_p(-4)):
        raise DesktopChanged('无法切换到物理像素坐标。')
    here = _desktop_name(user.GetThreadDesktop(win32api.GetCurrentThreadId()))
    active = user.OpenInputDesktop(0, False, 1)
    try:
        if not active or here.casefold() != 'default' or _desktop_name(active) != here:
            raise DesktopChanged('系统已切换桌面，请返回后重新连接。')
    finally:
        if active:
            user.CloseDesktop(active)


def monitors_now():
    rows = [tuple(m[2]) for m in win32api.EnumDisplayMonitors(None, None)]
    return tuple(sorted(rows, key=lambda r: (r[:2] != (0, 0), r)))


def visible_layers():
    layers = []

    def visit(h, _):
        try:
            if not gui.IsWindowVisible(h) or gui.IsIconic(h):
                return
            cloaked = w.DWORD()
            if not dwm.DwmGetWindowAttribute(h, 14, ct.byref(cloaked), 4) and cloaked.value:
                return
            rect = tuple(gui.GetWindowRect(h))
            if rect[2] > rect[0] and rect[3] > rect[1]:
                layers.append(Layer(h, pid(h), rect))
        except gui.error:
            pass  # A transient tooltip closed.

    gui.EnumWindows(visit, None)
    return tuple(layers)


def read_surface(dc, rect):
    """Copy a top-down DIB. A memory DC can exercise this path without desktop access."""
    x, y, width, height = rect
    mem = gui.CreateCompatibleDC(dc)
    bitmap = previous = None
    try:
        header = ct.create_string_buffer(struct.pack('<IiiHH6I', 40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0))
        addr = ct.c_void_p()
        bitmap = gdi.CreateDIBSection(dc, header, 0, ct.byref(addr), None, 0)
        if not bitmap:
            raise ct.WinError(ct.get_last_error())
        previous = gui.SelectObject(mem, bitmap)
        gui.BitBlt(mem, 0, 0, width, height, dc, x, y, con.SRCCOPY | 0x40000000)
        gdi.GdiFlush()
        pixels = np.ctypeslib.as_array((ct.c_uint8 * (4 * height * width)).from_address(addr.value))
        return cv2.cvtColor(pixels.reshape(height, width, 4), cv2.COLOR_BGRA2BGR)
    finally:
        if previous:
            gui.SelectObject(mem, previous)
        if bitmap:
            gui.DeleteObject(bitmap)
        gui.DeleteDC(mem)


def mask_control(image, rect, layer):
    left, top, right, bottom = layer.bounds
    x0 = max(0, left - rect[0])
    y0 = max(0, top - rect[1])
    x1 = min(rect[2], right - rect[0])
    y1 = min(rect[3], bottom - rect[1])
    if x1 > x0 and y1 > y0:
        image[y0:y1, x0:x1] = (49, 42, 37)


class _Mouse(ct.Structure):
    _fields_ = [
        ('dx', w.LONG),
        ('dy', w.LONG),
        ('data', w.DWORD),
        ('flags', w.DWORD),
        ('time', w.DWORD),
        ('extra', ct.c_size_t),
    ]


class _Input(ct.Structure):
    # MOUSEINPUT is the largest union member of INPUT.
    _fields_ = [('type', w.DWORD), ('mouse', _Mouse)]


user.SendInput.argtypes = [w.UINT, ct.POINTER(_Input), ct.c_int]
user.SendInput.restype = w.UINT


def _packet(flag, xy=(0, 0)):
    return _Input(0, _Mouse(*xy, 0, flag, 0, 0))


def _send(*events):
    return user.SendInput(len(events), (_Input * len(events))(*events), ct.sizeof(_Input))


def _held():
    # A keyboard confirmation often arrives with Ctrl and Return still held.
    return any(user.GetAsyncKeyState(k) & 0x8000 for k in (1, 2, 4, 5, 6, 13, 16, 17, 18, 91, 92))


class Desktop:
    desktop = True
    hwnd = owner = 0  # Scope marker. Never use it as a Win32 window for dispatch.

    def __init__(self, exclude=()):
        self.exclude = frozenset((os.getpid(), *exclude))
        self.hosts = frozenset(p for p in exclude if p and p != os.getpid())
        self.capture_lock = threading.Lock()
        self.monitors = self.layout()
        self.rect = desktop_rect(self.monitors)

    def layout(self):
        require_interactive()
        monitors = monitors_now()
        if desktop_rect(monitors) != tuple(user.GetSystemMetrics(i) for i in (76, 77, 78, 79)):
            raise DesktopChanged('显示器坐标系不一致。请重新连接。')
        return monitors

    def check(self):
        if self.layout() != self.monitors:
            raise DesktopChanged('显示器布局发生变化，请重新连接。')
        return self.rect

    @property
    def caption(self):
        n = len(self.monitors)
        return '整个桌面' if n == 1 else f'整个桌面 · {n} 块屏幕'

    def _read(self, rect):
        require_interactive()
        layers = visible_layers()
        dc = gui.GetDC(0)
        try:
            image = read_surface(dc, rect)
        finally:
            gui.ReleaseDC(0, dc)
        # An unsupported capture-exclusion API must never produce a recursive preview.
        visible = []
        for layer in layers:
            if layer.owner in self.exclude:
                affinity = w.DWORD()
                if user.GetWindowDisplayAffinity(layer.hwnd, ct.byref(affinity)) and affinity.value == 0x11:
                    continue  # Removed by DWM. Real hit-testing still vetoes every LiveCU window.
                mask_control(image, rect, layer)
            visible.append(layer)
        return image, visible

    def capsule_covers(self, xy):
        if not self.hosts:
            return False
        hits = []

        def check(h, _):
            try:
                if pid(h) in self.hosts and gui.IsWindowVisible(h) and not gui.IsIconic(h):
                    if inside(gui.GetWindowRect(h), xy):
                        hits.append(h)
            except gui.error:
                pass

        gui.EnumWindows(check, None)
        return bool(hits)

    def make_room(self, frame, point, notify, alive):
        """Only the capsule can move itself. Never move or reveal a third-party window."""
        xy = frame.display(point)
        if not self.capsule_covers(xy):
            return
        notify(xy)
        deadline = clock() + 1.15
        while self.capsule_covers(xy):
            if not alive():
                raise InterruptedError('本次操作已撤销。')
            if clock() >= deadline:
                raise DesktopChanged('请移开悬浮窗后重试。')
            time.sleep(0.018)
        if not alive():
            raise InterruptedError('本次操作已撤销。')

    def capture(self, method='desktop'):
        with self.capture_lock:
            start = clock()
            rect = self.check()
            image, layers = self._read(rect)
            self.check()
            return Frame(image, start, clock(), rect, 0, 0, Scene(self.monitors, tuple(layers)))

    def _hit(self, xy, layer):
        require_interactive()
        h = gui.WindowFromPoint(xy)
        if not h or pid(h) in self.exclude:
            raise DesktopChanged('请将悬浮窗移开后重试。')
        top = root(h)
        if (
            not top
            or layer.hwnd != top
            or pid(top) != layer.owner
            or tuple(gui.GetWindowRect(top)) != layer.bounds
        ):
            raise DesktopChanged('目标被遮挡或位置发生了变化，请重试。')
        if not gui.IsWindowVisible(h) or not gui.IsWindowEnabled(h) or user.IsHungAppWindow(top):
            raise DesktopChanged('目标不可用。')
        return h, pid(h), tuple(gui.GetWindowRect(h))

    def bind(self, frame, point):
        if not frame.scene or frame.scene.monitors != self.monitors or self.check() != frame.rect:
            raise DesktopChanged('屏幕布局已变化。')
        xy = frame.display(point)
        index = monitor_for(self.monitors, xy)
        layer = frame.scene.at(xy)
        if layer is None:
            raise DesktopChanged('没有可用的窗口，请重试。')
        if layer.owner in self.exclude:
            raise DesktopChanged('落点被 LiveCU 挡住，请把悬浮窗移开后重试。')
        return Target(xy, index, layer, *self._hit(xy, layer))

    def valid_target(self, frame, point, target):
        try:
            return bool(target and self.bind(frame, point) == target)
        except (OSError, gui.error, RuntimeError):
            return False

    def _wait_keys(self, alive):
        until = clock() + 1.4
        while _held():
            if clock() > until or not alive():
                raise DesktopChanged('请松开按键和鼠标后重试。')
            time.sleep(0.012)

    def _move(self, target):
        require_interactive()
        xy = input_xy(self.rect, target.xy)
        if _send(_packet(0xC001, xy)) != 1:
            raise DesktopChanged('无法将鼠标移动到已确认的位置。')
        until = clock() + 0.075
        while tuple(gui.GetCursorPos()) != target.xy:
            if clock() >= until:
                raise DesktopChanged('鼠标未到达已确认的位置。')
            time.sleep(0.002)

    def _press(self, target, point, gate):
        require_interactive()
        if _held() or tuple(gui.GetCursorPos()) != target.xy:
            raise DesktopChanged('鼠标或按键状态已改变。')
        if not gate():
            raise InterruptedError('本次操作已撤销。')
        # Commit down/up as a single packet. Never retry a down, even on partial delivery.
        down = clock()
        count = _send(_packet(0x02), _packet(0x04))
        returned = clock()
        if count != 2:
            if count == 1:
                _send(_packet(0x04))
                raise RuntimeError('已发送按下，但无法确认抬起状态，请检查屏幕。')
            raise DesktopChanged('系统未接受本次鼠标输入。')
        return dict(press=down, release=returned, returned=returned, transport='SendInput')

    def click_approved(self, source, point, target, gate, alive):
        if not target or not alive():
            raise InterruptedError('确认已失效。')
        start = clock()
        self._wait_keys(alive)
        # Verify again after waiting for modifier keys. A stale window must not even move the cursor.
        current = self.capture()
        if (
            not same_pixels(source, current, point)
            or not self.valid_target(current, point, target)
            or not alive()
        ):
            raise DesktopChanged('画面或目标已改变，请重新发指令。')
        self._move(target)
        if not self.valid_target(current, point, target) or not alive():
            raise DesktopChanged('落点已被遮挡，未按下鼠标。')
        event = self._press(target, point, gate)
        event.update(
            start=start, at=list(point), screen=list(target.xy), monitor=target.monitor + 1, child=target.child
        )
        return event
