"""CPU safety, geometry and Windows GDI checks on the isolated desktop.
No personal pixels and no system cursor movement/injection. Intercept at the SendInput boundary.
"""

import struct, unittest
from unittest.mock import patch
from pathlib import Path
from isolated import require_private

require_private()
import numpy as np
from livecu import desktop as d
from livecu.window import gui, pid, con, Frame, dpi

dpi()
from fixtures import Message
from livecu.video import unchanged, changes
from livecu.focus import crop_bounds, compact_regions, compact_axis, unpack


def pair():
    area = (-640, -160, 960, 540)
    coords = ((-640, -160, 0, 380), (0, 0, 320, 320))
    layer = d.Layer(82, 72, (-600, -120, -120, 100))
    scene = d.Scene(coords, (layer,))
    img = np.zeros((540, 960, 3), 'uint8')
    img[40:260, 40:520] = 210
    return (Frame(img, 0, 0, area, 0, 0, scene), Frame(img.copy(), 0, 0, area, 0, 0, scene))


class DesktopChecks(unittest.TestCase):
    def test_late_decline_preserves_the_next_request(self):
        from types import SimpleNamespace as NS
        from livecu.controller import Controller
        from livecu.policy import Permit
        from livecu.speech import Signal
        import threading

        for boundary in ('callback', 'interrupt'):
            with self.subTest(boundary=boundary):
                ctrl = Controller.__new__(Controller)
                ctrl.closed = False
                ctrl.jobs = threading.Condition()
                ctrl.pending = ctrl.proposed = ctrl.last_partial = None
                engine = NS(interrupt=lambda tag: True)
                gate = Permit(engine)
                ctrl.policy = NS(gate=gate)
                first = gate.new()
                events = []
                queued = []
                def start_again():
                    next_tag = ctrl._onset(1.01)
                    queued.append(('prime', NS(tag=next_tag), None))
                    ctrl.pending = queued[-1]
                def notify(name, **values):
                    events.append(name)
                    if boundary == 'callback' and name == 'speech':
                        start_again()
                def interrupt(old):
                    if boundary == 'interrupt' and old == first:
                        # A cancelled revision is unusable even during a slow STOP.
                        self.assertFalse(gate.valid(gate.rev))
                        start_again()
                    return True
                engine.interrupt = interrupt
                ctrl._event = notify
                p = NS(tag=first, final=True, stable=True, onset=0, latest=.5, ready=1, ms=500)
                ctrl._signal(p, Signal(None, 'smart', '先别点击', 'stop'), 1)
                self.assertEqual(len(queued), 1)
                self.assertIs(ctrl.pending, queued[0])
                self.assertEqual(events, ['speech', 'onset'])
                self.assertFalse(gate.valid(first))
                new = queued[0][1].tag
                self.assertTrue(gate.valid(new))
                self.assertFalse(ctrl.stop('late', expected=first))
                self.assertTrue(gate.valid(new))
                self.assertTrue(ctrl.stop('manual'))
                self.assertFalse(gate.valid(new))
                self.assertIsNone(ctrl.pending)

    def test_moved_before_preview_revokes_only_this_request(self):
        from types import SimpleNamespace as NS
        from unittest.mock import Mock
        from livecu.controller import Controller
        from livecu.policy import Permit
        ctrl = Controller.__new__(Controller)
        ctrl.w, ctrl.video, ctrl._event = Mock(), Mock(), Mock()
        ctrl.closed = False
        gate = Permit(Mock())
        ctrl.policy = NS(gate=gate)
        c = NS(tag=gate.new(), observation=NS(frame=object()), point=(12, 22))
        ctrl.w.bind.side_effect = d.DesktopChanged('moved')
        self.assertFalse(ctrl._bind_preview(c))
        self.assertFalse(gate.valid(c.tag))
        ctrl._event.assert_called_once_with('blocked', tag=c.tag, message='moved', manual=False)
        ctrl.video.refresh.assert_called_once_with()
        ctrl.w.check.assert_called_once_with()
        new = gate.new()
        self.assertFalse(ctrl._bind_preview(c))
        self.assertTrue(gate.valid(new))
        self.assertEqual(ctrl._event.call_count, 1)
        c.tag = new
        ctrl.w.bind.side_effect = None
        self.assertTrue(ctrl._bind_preview(c))
        self.assertIs(c.target, ctrl.w.bind.return_value)
        self.assertTrue(gate.valid(new))
        ctrl.w.make_room.side_effect = d.DesktopChanged('covered')
        ctrl.w.check.side_effect = d.DesktopChanged('monitor layout')
        with self.assertRaisesRegex(d.DesktopChanged, 'monitor layout'):
            ctrl._bind_preview(c)
        self.assertEqual(ctrl._event.call_count, 1)

    def test_wait_for_three_fresh_draws_or_abstain(self):
        from desktop_fixture import stable_client
        from unittest.mock import Mock
        a = np.zeros((25,80,3),'uint8')
        a[5:22,2:58] = 190
        def sample(seq):
            return Frame(a.copy() if seq%2 else 255-a,seq,seq,(10,20,80,25),1,2)
        win=Mock()
        with patch('desktop_fixture.time.sleep'), patch.object(gui,'RedrawWindow') as redraw:
            win.capture.side_effect=[sample(i) for i in range(13)]+[sample(14),sample(16)]
            self.assertEqual(stable_client(win).end,16)
            redraw.assert_not_called()
            win.capture.side_effect=[sample(i) for i in range(60)]
            with self.assertRaisesRegex(RuntimeError,'did not settle after repaint'):
                stable_client(win)
            self.assertEqual(redraw.call_count,2)
            self.assertEqual(win.check.call_count,2)

    def test_private_repaint_then_three_new_reads(self):
        from desktop_fixture import stable_client
        with Message() as dialog:
            actual = dialog.w.capture
            seed = actual('print')
            count = 0
            def flicker(method):
                nonlocal count
                count += 1
                if count <= 18:
                    return Frame(seed.bgr if count%2 else 255-seed.bgr,
                                 0,0,seed.rect,seed.hwnd,seed.pid)
                return actual(method)
            with patch.object(dialog.w,'capture',side_effect=flicker):
                f = stable_client(dialog.w)
            self.assertGreaterEqual(count,21)
            self.assertEqual(f.hwnd,dialog.w.hwnd)
            self.assertGreater(f.end,seed.end)

    def test_private_movement_drops_all_partial_reads(self):
        from desktop_fixture import fresh_client
        from unittest.mock import Mock
        a = np.zeros((25,80,3),'uint8')
        a[5:22,2:58] = 190
        win = Mock(hwnd=10, owner=30)
        rect = (120, 60, 80, 25)
        win.check.return_value = rect
        def sample(i):
            return Frame(a.copy(), i, i, rect, 10, 30)
        def changed():
            return RuntimeError('Target moved while reading')
        with patch('desktop_fixture.time.sleep'):
            win.capture.side_effect = [sample(1),sample(2),changed(),changed(),sample(5),sample(6),sample(7)]
            self.assertEqual(fresh_client(win, True).end, 7)
            win.capture.side_effect = [changed() for _ in range(5)]
            with self.assertRaisesRegex(d.DesktopChanged, 'moved during capture'):
                fresh_client(win)
            win.capture.side_effect = RuntimeError('Target closed')
            with self.assertRaisesRegex(RuntimeError, 'Target closed'):
                fresh_client(win)

    def test_private_real_motion_does_not_rebind(self):
        from desktop_fixture import fresh_client
        with Message() as dialog:
            win = dialog.w
            original = win.capture
            x, y, *_ = gui.GetWindowRect(win.hwnd)
            flags = con.SWP_NOSIZE | con.SWP_NOACTIVATE | con.SWP_NOZORDER
            def move(method):
                frame = original(method)
                gui.SetWindowPos(win.hwnd, 0, x+25, y, 0, 0, flags)
                return frame
            try:
                with patch.object(win, 'capture', side_effect=move):
                    with self.assertRaisesRegex(d.DesktopChanged,'moved during capture'):
                        fresh_client(win)
            finally:
                gui.SetWindowPos(win.hwnd, 0, x, y, 0, 0, flags)
            self.assertEqual(fresh_client(win, True).rect, win.check())

    def test_same_drawn_button_only(self):
        import cv2
        from livecu.focus import shared_outline
        img=np.zeros((170,330,3),np.uint8)+244
        rect=(0,0,330,170)
        a,b=(110,30),(138,32)
        self.assertFalse(shared_outline(img,rect,a,b))
        for x,y in [(30,18),(162,18),(30,55)]:
            cv2.rectangle(img,(x,y),(x+118,y+27),(75,75,75),1)
        self.assertTrue(shared_outline(img,rect,a,b))
        self.assertFalse(shared_outline(img,rect,b,(173,32)))
        self.assertFalse(shared_outline(img,rect,b,(130,65)))
        self.assertFalse(shared_outline(img,(80,0,330,170),a,b))
        self.assertFalse(shared_outline(img,rect,(31,32),(71,32)))
        self.assertFalse(shared_outline(img,rect,a,(115,42)))

    def test_noninteractive_block(self):
        with self.assertRaises(d.DesktopChanged):
            d.Desktop()
        with self.assertRaises(d.DesktopChanged):
            d.require_interactive()

    def test_multidisplay(self):
        for layout in [
            ((0, 0, 2560, 1600), (-3840, 12, 0, 2172)),
            ((0, 0, 3200, 2136), (744, -1440, 3304, 0)),
            ((0, 0, 1920, 1080), (-1080, -420, 0, 1500), (1920, 0, 4480, 1440)),
        ]:
            rect = d.desktop_rect(layout)
            for idx, m in enumerate(layout):
                for x in range(m[0], m[2]):
                    xy = x, m[1] + (x - m[0]) % (m[3] - m[1])
                    self.assertEqual(idx, d.monitor_for(layout, xy))
                    ax, ay = d.input_xy(rect, xy)
                    self.assertEqual((rect[0] + ax * rect[2] // 65536, rect[1] + ay * rect[3] // 65536), xy)
        with self.assertRaises(d.DesktopChanged):
            d.monitor_for(((0, 0, 1280, 720), (-1024, 250, 0, 950)), (-200, 0))
        with self.assertRaises(d.DesktopChanged):
            d.input_xy((0, 0, 100, 80), (100, 15))

    def test_local_comparison(self):
        a, b = pair()
        self.assertEqual(a.display((220, 120)), (-420, -40))
        b.bgr[:, 710:] = 255
        self.assertTrue(unchanged(a, b, (220, 120)))
        b.bgr[120, 220] = 0
        self.assertFalse(unchanged(a, b, (220, 120)))
        a, b = pair()
        b.bgr[111:127, 246:254] = 0
        self.assertFalse(unchanged(a, b, (220, 120)))
        a, b = pair()
        b.scene = d.Scene(b.scene.monitors, (d.Layer(92, 98, (-600, -120, -120, 100)),))
        self.assertFalse(unchanged(a, b, (220, 120)))
        a, b = pair()
        b.scene = d.Scene(((0, 0, 960, 540),), a.scene.layers)
        self.assertFalse(unchanged(a, b, (220, 120)))

    def test_clipped_crop(self):
        a, b = pair()
        a.rect = (-1630, -250, 3010, 1750)
        a.scene = d.Scene(
            ((-1630, -250, 0, 1350), (0, 0, 1380, 1500)), (d.Layer(1, 2, (-1840, -260, -350, 1300)),)
        )
        self.assertEqual((0, 0, 1280, 900), crop_bounds(a, (120, 128)))
        self.assertEqual((0, 510, 1280, 1410), crop_bounds(a, (1150, 960)))
        # A coarse point on the other monitor can receive a second look at that
        # monitor. A point in the unpopulated strip above it cannot.
        self.assertEqual((1630, 250, 3010, 1750), crop_bounds(a, (2860, 1200)))
        self.assertIsNone(crop_bounds(a, (2860, 180)))

    def test_small_full_hd_dialog(self):
        a, _ = pair()
        a.rect = (0, 0, 1920, 1080)
        monitors = ((0, 0, 1920, 1080),)
        a.scene = d.Scene(monitors, (d.Layer(1, 2, (1210, 640, 1460, 770)), d.Layer(2, 3, monitors[0])))
        self.assertEqual((1210, 640, 1460, 770), crop_bounds(a, (1244, 708)))
        self.assertIsNone(crop_bounds(a, (123, 458)))

    def test_change_sampling(self):
        for width, height in [(2560, 1440), (2561, 1441)]:
            scene = d.Scene(((0, 0, width, height),), ())
            a = Frame(np.zeros((height, width, 3), 'uint8'), 0, 1, (0, 0, width, height), 0, 0, scene)
            b = Frame(a.bgr.copy(), 0, 1, a.rect, 0, 0, scene)
            self.assertEqual(changes(a, b), 0.0)
            b.bgr[125:159, 337:429] = 255
            expected = np.count_nonzero(b.bgr[::2, ::2, 0])
            self.assertAlmostEqual(changes(a, b), 4 * expected / 750000)

    def test_stale_before_and_after_move(self):
        a, b = pair()
        pt = (220, 120)
        target = d.Target(a.display(pt), 0, a.scene.layers[0], 74, 72, (-500, -80, -400, -10))
        desk = d.Desktop.__new__(d.Desktop)
        from unittest.mock import Mock

        desk._wait_keys = Mock()
        desk.capture = Mock(return_value=b)
        desk._move = Mock()
        desk._press = Mock()
        gate = Mock(return_value=True)
        desk.valid_target = Mock(return_value=True)
        b.bgr[120, 220] = 0
        with self.assertRaises(d.DesktopChanged):
            desk.click_approved(a, pt, target, gate, lambda: True)
        desk._move.assert_not_called()
        b.bgr[120, 220] = 210
        desk.valid_target = Mock(side_effect=[True, False])
        with self.assertRaises(d.DesktopChanged):
            desk.click_approved(a, pt, target, gate, lambda: True)
        desk._move.assert_called_once_with(target)
        desk._press.assert_not_called()
        gate.assert_not_called()

    def test_visible_regions_round_trip(self):
        self.assertEqual(compact_axis([(950, 1250), (20, 510), (40, 130)]), ([526, 12, 32], 838))
        image = np.zeros((1440, 3600, 3), 'uint8')
        monitors = ((0, 0, 1920, 1440), (-1680, 0, 0, 1440))
        for y in (0, 770):
            first = d.Layer(23, 67, (-1480, 250, -940, 564))
            second = d.Layer(72, 82, (420, y + 60, 725, y + 381))
            scene = d.Scene(monitors, (first, second))
            f = Frame(image.copy(), 0, 1, (-1680, 0, 3600, 1440), 0, 0, scene)
            f.bgr[300:448, 370:522] = 187
            f.bgr[y + 90 : y + 289, 2233:2375] = 122
            board, tiles = compact_regions(f)
            self.assertEqual(len(tiles), 2)
            self.assertIsNone(unpack(f, tiles, (0, 0)))
            for (l, t, r, b), (a, c, p, q), layer in tiles:
                np.testing.assert_array_equal(board[t:b, l:r], f.bgr[c:q, a:p])
                self.assertEqual(unpack(f, tiles, (l, t)), (a, c))
                self.assertEqual(unpack(f, tiles, (r - 1, b - 1)), (p - 1, q - 1))
            covered = d.Layer(19, 77, (-1600, 20, -700, 820))
            f.scene = d.Scene(monitors, (covered, first, second))
            _, tiles = compact_regions(f)
            self.assertNotIn(first, [l for _, _, l in tiles])
            f.scene = d.Scene(monitors, (first, second))
            f.bgr[:, 1680:] = 0
            self.assertIsNone(compact_regions(f))

    def test_reject_during_refinement(self):
        from livecu.focus import verify_region
        from livecu.policy import Candidate, Policy
        from livecu.engine import Part
        from livecu.speech import Signal
        from livecu.video import Observation
        from unittest.mock import Mock

        frame = Frame(
            np.zeros((1080, 1920, 3), 'uint8'),
            0,
            1,
            (0, 0, 1920, 1080),
            0,
            0,
            d.Scene(((0, 0, 1920, 1080),), (d.Layer(9, 10, (202, 214, 633, 480)),)),
        )
        q = Mock(ctx=8192)
        q.prompt.return_value = [Part((2,))] * 3
        policy = Policy(q)
        tag = policy.gate.new()
        cand = Candidate(
            tag,
            Observation(frame, Part((1,)), 0.0, 1.0),
            {},
            [],
            Signal(None, 'text', 'Test', 'target'),
            False,
            0,
            0,
            (371, 315),
            policy.version,
        )
        vision = Mock()

        def revoke(_):
            policy.gate.cancel('stop during local image')
            return Part((3,)), 0.0

        vision.encode.side_effect = revoke
        with self.assertRaises(InterruptedError):
            verify_region(policy, vision, cand)
        q.infer.assert_not_called()
        self.assertFalse(policy.history)
        self.assertEqual(policy.done, 0)

    def test_ambiguous_label_requires_two_matching_views_of_one_window(self):
        from livecu.focus import verify_region
        from livecu.policy import Candidate, Policy
        from livecu.engine import Part
        from livecu.speech import Signal
        from livecu.video import Observation
        from unittest.mock import Mock

        image=np.zeros((1080,1920,3),'uint8')
        scene=d.Scene(((0,0,1920,1080),),(d.Layer(52,60,(1300,300,1700,480)),))
        frame=Frame(image,0.,1.,(0,0,1920,1080),0,0,scene)
        q=Mock(ctx=8192)
        q.prompt.return_value=[Part((2,))]*3
        q.user.return_value=[Part((3,))]
        policy=Policy(q)
        vision=Mock()
        vision.encode.return_value=Part((1,)),0.
        support=Part((4,))
        signal=Signal(Part((5,)),'smart','请选右边那个走','target',
                      {'ambiguous_label':True,'homophone':'否'},support)
        def trial(pt,*readings):
            c=Candidate(policy.gate.new(),Observation(frame,Part((1,)),0.,1.),
                        dict(output='811,371',finish='stop',ms=0.),[],
                        signal,False,0,0,pt,policy.version)
            q.user.reset_mock()
            q.infer.reset_mock()
            q.infer.side_effect=[dict(output=s,finish='stop',ms=1.) for s in readings]
            result=verify_region(policy,vision,c)
            self.assertEqual(q.infer.call_count,len(readings))
            for call in q.user.call_args_list:
                self.assertIn(support,call.args[0])
                self.assertNotIn(signal.part,call.args[0])
                self.assertNotIn(signal.preview,call.args[0])
            self.assertIs(result.signal,signal)
            self.assertIsNone(result.region_turn)
            self.assertFalse(policy.history)
            return result.point
        self.assertEqual(trial((1620,394),'500,500','500,500'),(1500,390))
        self.assertIsNone(trial((1620,394),'500,500','750,500'))
        self.assertIsNone(trial((1620,394),'500,500','NONE'))
        self.assertIsNone(trial((1620,394),'NONE'))
        self.assertIsNone(trial((800,394)))

    def test_window_qualifier_is_not_a_button(self):
        from livecu.focus import window_side, named_layer
        from livecu.speech import Signal
        def side(text, mode='smart', decision='target', **detail):
            return window_side(Signal(None, mode, text, decision, detail))
        self.assertEqual(side('在左边的那个窗口里点选项'), '左')
        self.assertEqual(side('请点，右侧提示框的按钮'), '右')
        for s in ('点左边的按钮', '点对话框右侧', '把右边窗口左侧的按钮按下', '选右边那个否'):
            self.assertIsNone(side(s))
        self.assertIsNone(side('点左边窗口', correction=True))
        self.assertIsNone(side('点左边窗口', decision='stop'))
        self.assertIsNone(side('点左边窗口', mode='direct'))
        a = (None, (30, 5, 200, 105), 'a')
        b = (None, (210, 50, 550, 205), 'b')
        self.assertEqual(named_layer('右', [b, a]), 'b')
        self.assertEqual(named_layer('左', [b, a]), 'a')
        for tiles in ([a], [a,b,a], [a, (None,(190,50,290,210),'c')],
                      [a, (None,(210,200,360,320),'d')]):
            self.assertIsNone(named_layer('左', tiles))

    def test_conflicting_spoken_window_needs_two_fresh_readings(self):
        from livecu.focus import verify_region
        from livecu.policy import Candidate, Policy
        from livecu.engine import Part
        from livecu.speech import Signal
        from livecu.video import Observation
        from unittest.mock import Mock

        image = np.zeros((1000, 2500, 3), 'uint8')
        for x in (120, 1750):
            image[150:240, x + 55:x + 155] = 155
        scene = d.Scene(((-1250,0,0,1000),(0,0,1250,1000)),
                        (d.Layer(66,71,(500,120,900,300)), d.Layer(52,60,(-1130,120,-730,300))))
        frame = Frame(image, 0., 1., (-1250,0,2500,1000), 0, 0, scene)
        q = Mock(ctx=8192)
        q.prompt.return_value = [Part((2,))]*3
        q.user.return_value = [Part((3,))]
        q.history_reply.return_value = Part((5,))
        policy = Policy(q)
        vision = Mock()
        vision.encode.return_value = Part((1,)), 0.
        def test(side, point, *outputs):
            s = Signal(Part((4,)), 'smart', f'请点{side}边对话框的关闭按钮', 'target')
            c = Candidate(policy.gate.new(), Observation(frame, Part((1,)), 0., 1.),
                          dict(output='NONE' if point is None else '100,200', finish='stop', ms=0.),
                          [], s, False, 0, 0, point, policy.version)
            q.infer.reset_mock()
            q.infer.side_effect = [dict(output=x, finish='stop', ms=1.) for x in outputs]
            result = verify_region(policy, vision, c)
            self.assertEqual(len(outputs), q.infer.call_count)
            self.assertTrue(result.answer['focus']['packed']['window_conflict'])
            self.assertIsNone(result.target)
            self.assertFalse(policy.history)
            return result.point
        first, second = (320,210), (1950,210)
        # The pair is in reverse Z order and the left monitor has a negative origin.
        self.assertEqual(test('左',first,'750,500','500,500','500,500'), first)
        self.assertEqual(test('右',first,'750,500','500,500','500,500'), second)
        self.assertIsNone(test('左',first,'750,500','NONE'))
        self.assertIsNone(test('左',first,'750,500','500,500','900,500'))
        self.assertIsNone(test('左',second,'750,500'))
        self.assertIsNone(test('左',None,'750,500'))
        self.assertIsNone(test('右',first,'NONE'))

    def test_unparsed_answer_cannot_supply_a_point(self):
        from livecu.focus import verify_region
        from livecu.policy import Candidate, Policy, parse_xy
        from livecu.engine import Part
        from livecu.speech import Signal
        from livecu.video import Observation
        from unittest.mock import Mock

        image = np.zeros((1000, 2500, 3), 'uint8')
        for x in (120, 1750):
            image[150:240, x + 55 : x + 155] = 155
        scene = d.Scene(
            ((0, 0, 2500, 1000),),
            (d.Layer(52, 60, (120, 120, 520, 300)), d.Layer(66, 71, (1750, 120, 2150, 300))),
        )
        frame = Frame(image, 0.0, 1.0, (0, 0, 2500, 1000), 0, 0, scene)
        q = Mock(ctx=8192)
        q.prompt.return_value = [Part((2,))] * 3
        q.user.return_value = [Part((2,))]
        policy = Policy(q)
        vision = Mock()
        vision.encode.return_value = Part((1,)), 0.0

        def predict(raw, finish, more):
            ans = dict(output=raw, finish=finish, ms=0.0)
            self.assertIsNone(parse_xy(ans))
            c = Candidate(
                policy.gate.new(),
                Observation(frame, Part((1,)), 0.0, 1.0),
                ans,
                [],
                Signal(None, 'text', 'Target', 'target'),
                False,
                0,
                0,
                None,
                policy.version,
            )
            q.infer.reset_mock()
            q.infer.side_effect = [dict(output=s, finish='stop', ms=1.0) for s in more]
            result = verify_region(policy, vision, c)
            self.assertEqual(q.infer.call_count, len(more))
            self.assertIsNone(c.point)
            self.assertIsNone(result.target)
            self.assertFalse(policy.history)
            return result.point

        for ans in ('42 100 extra', '50 100 200', '1\n3', '-20 300', '9999 0'):
            self.assertIsNone(predict(ans, 'stop', []))
        for finish in ('cancel', 'length'):
            self.assertIsNone(predict('888 999', finish, []))
        self.assertIsNone(predict('888 999', 'stop', ['NONE']))
        self.assertIsNone(predict('888 999', 'stop', ['250,500', '500 500']))
        for raw in ('888 999', '25 13'):
            self.assertEqual(predict(raw, 'stop', ['250,500', '500,500']), (320, 210))
        # The first two spatial predictions differ by over 42% of the window.
        # Only a third, independently normalized reading within 8 px is usable.
        for other in ('NONE', '500,500', '871 500', '875,900', '2,500'):
            self.assertIsNone(predict('NONE', 'stop', ['250,500', '960,500', other]))
        self.assertEqual(predict('NONE', 'stop', ['250,500', '960,500', '871,500']), (504, 210))

    def test_repeat_only_vetoes(self):
        from livecu.focus import matches_repeat
        from livecu.speech import Signal
        from types import SimpleNamespace
        from dataclasses import replace
        from threading import RLock

        a, _ = pair()
        old = d.Target(a.display((200, 100)), 0, a.scene.layers[0], 30, 40, (-500, -90, -400, 5))
        p = SimpleNamespace(lock=RLock(), last_target=None)
        c = SimpleNamespace(target=old, signal=Signal(None, 'direct', 'same button as last time', 'target'))
        self.assertFalse(matches_repeat(p, c))
        p.last_target = old
        for s in ('same button as last time', '再点一次。', 'Click again!'):
            c.signal.preview = s
            c.target = replace(old, xy=(old.xy[0] + 5, old.xy[1]))
            self.assertTrue(matches_repeat(p, c))
            for change in (
                dict(child=20),
                dict(monitor=2),
                dict(owner=45),
                dict(xy=(-407, -60)),
                dict(layer=replace(old.layer, hwnd=13)),
                dict(bounds=(1, 2, 3, 4)),
            ):
                c.target = replace(old, **change)
                self.assertFalse(matches_repeat(p, c))
        c.signal.preview = 'Click the other dialog'
        self.assertTrue(matches_repeat(p, c))
        self.assertEqual(p.last_target, old)

    def test_refresh_across_click(self):
        from livecu.video import VideoStream
        from livecu.engine import Part
        from livecu.window import clock
        from unittest.mock import Mock
        from dataclasses import replace

        w, vision = Mock(), Mock()
        a, _ = pair()
        w.capture.side_effect = lambda _: replace(a, start=clock(), end=clock())
        vision.encode.return_value = (Part((1,)), 0.0)
        with VideoStream(w, vision, fps=30, method='desktop') as v:
            before = v.latest()
            v.refresh()
            after = v.latest()
            self.assertGreater(after.serial, before.serial)
            self.assertGreaterEqual(after.frame.start, v.fresh_after)
            self.assertIsNot(after.details, before.details)
            self.assertIsNotNone(after.temporal)
            with self.assertRaises(TimeoutError):
                v.latest(0.14, after=after.serial)

    def test_earlier_audio_is_unchanged(self):
        from livecu.engine import Part
        from livecu.policy import live_history, token_count

        label = Part((19,))
        image = Part((72,) * 426, b'current', 'image', 424)
        motion = Part((73,) * 50, b'joint', 'video', 48)
        audio = Part((74,) * 3, b'utterance', 'audio', 3)
        msg, stamp, request, answer = (Part((i,)) for i in range(4))
        row = [msg, stamp, motion, stamp, image, request, audio, answer]
        history = [row, row[:], row[:]]
        compact = live_history(history, 1, label)
        self.assertEqual(compact[0], [msg, label, request, audio, answer])
        self.assertIs(compact[1][3], audio)
        self.assertIs(compact[-1], history[-1])
        self.assertLess(token_count(compact[0]), token_count(history[0]))
        self.assertEqual(history[0][2], motion)
        self.assertIs(live_history(history, None, label), history)
        self.assertIs(live_history(history, 3, label), history)
        with self.assertRaises(ValueError):
            live_history(history, 0, label)

    def test_region_cache_scope(self):
        from livecu.focus import detail_features, DETAIL_LIMIT
        from livecu.video import Observation
        from livecu.engine import Part
        from unittest.mock import Mock

        a, b = pair()
        first = Observation(a, Part((1,)), 0.0, 0.0, 1)
        second = Observation(b, Part((1,)), 0.0, 0.0, 2)
        vision = Mock()
        vision.encode.return_value = (Part((2,)), 22.0)
        rect = ('crop', (0, 0, 190, 75))
        pixels = a.bgr[:75, :190]
        self.assertFalse(detail_features(vision, first, rect, pixels)[2])
        self.assertTrue(detail_features(vision, first, rect, pixels)[2])
        self.assertFalse(detail_features(vision, second, rect, pixels)[2])
        self.assertEqual(DETAIL_LIMIT, 6)
        for i in range(1,DETAIL_LIMIT):
            key=('crop', (i, 0, 190+i, 75))
            self.assertFalse(detail_features(vision, first, key, pixels)[2])
            self.assertIn(rect, first.details)
        self.assertEqual(len(first.details), DETAIL_LIMIT)
        self.assertFalse(detail_features(vision, first, ('margin', 0, 0, 190, 75), pixels)[2])
        self.assertEqual(len(first.details), DETAIL_LIMIT)
        self.assertNotIn(rect, first.details)
        self.assertIn(rect, second.details)
        self.assertEqual(vision.encode.call_count, DETAIL_LIMIT+2)

    def test_changed_qualifier_cannot_reuse_partial(self):
        from dataclasses import replace
        from livecu.controller import same_instruction
        from livecu.engine import Part
        from livecu.speech import Signal

        signal = Signal(Part((9,), b'a'), 'smart', '左边窗口里的打开', 'target',
                        {'path':'wordpieces','confidence':.85})
        self.assertTrue(same_instruction(signal,replace(signal,detail=dict(signal.detail,confidence=.92))))
        for different in (dict(preview='右边窗口里的打开'), dict(decision='uncertain'),
                          dict(mode='direct'),dict(part=None),dict(support=Part((10,),b'b')),
                          dict(detail={'path':'native'}),dict(detail=dict(signal.detail,correction=True)),
                          dict(detail=dict(signal.detail,ambiguous_label=True)),
                          dict(detail=dict(signal.detail,homophone='否'))):
            self.assertFalse(same_instruction(signal,replace(signal,**different)))

    def test_new_final_supersedes_old_details(self):
        from livecu.controller import Controller
        from livecu.speech import Signal
        from livecu.engine import Part
        from types import SimpleNamespace as NS
        import threading

        ctrl = Controller.__new__(Controller)
        ctrl.closed = False
        ctrl.jobs = threading.Condition()
        view = NS(serial=1)
        signal = Signal(Part((3,), b'old'), 'direct', 'same intent', 'target')
        c = NS(partial=True, observation=view, tag=1, signal=signal)
        ctrl.video = NS(current=view)
        ctrl.pending = ('decide', NS(tag=1, final=True), signal)
        self.assertTrue(ctrl._need_detail(c))
        from dataclasses import replace
        ctrl.pending = ('decide',NS(tag=1,final=True),replace(signal,support=Part((1,),b'v')))
        self.assertFalse(ctrl._need_detail(c))
        ctrl.pending = ('decide', NS(tag=1, final=True), signal)
        ctrl.video.current = NS(serial=2)
        self.assertFalse(ctrl._need_detail(c))
        ctrl.video.current = view
        ctrl.pending = (
            'decide',
            NS(tag=1, final=True),
            Signal(Part((3,), b'new'), 'direct', 'same intent', 'target'),
        )
        self.assertFalse(ctrl._need_detail(c))
        ctrl.closed = True
        self.assertFalse(ctrl._need_detail(c))

    def test_cancel_loading_drops_pending_desktop(self):
        import app
        from unittest.mock import Mock

        ui = Mock(loading=True, s=None, want=object())
        app.App.stop(ui)
        self.assertIsNone(ui.want)
        app.App.attach(ui)
        ui.protect_console.assert_not_called()

    def test_partial_capture_cleanup(self):
        from livecu.engine import Vision
        import tempfile, threading

        v = Vision.__new__(Vision)
        v.lock = threading.Lock()
        with tempfile.TemporaryDirectory() as folder:
            v.folder = Path(folder)

            def fail(path, blob):
                with path.open('wb') as fp:
                    fp.write(blob[:17])
                raise OSError('synthetic write error')

            with patch.object(Path, 'write_bytes', fail), self.assertRaises(OSError):
                v.encode(np.zeros((33, 31, 3), 'uint8'))
            self.assertEqual(list(v.folder.iterdir()), [])

    def test_mask(self):
        a, b = pair()
        layer = d.Layer(78, 32, (-680, -175, -310, 51))
        d.mask_control(a.bgr, a.rect, layer)
        self.assertTrue(np.all(a.bgr[:211, :330] == [49, 42, 37]))
        self.assertTrue(np.array_equal(a.bgr[211:], b.bgr[211:]))
        self.assertTrue(np.array_equal(a.bgr[:, 330:], b.bgr[:, 330:]))

    def test_native_dib(self):
        with Message() as dialog:
            dc = gui.GetDC(dialog.w.hwnd)
            mem = gui.CreateCompatibleDC(dc)
            bitmap = gui.CreateCompatibleBitmap(dc, 144, 80)
            old = gui.SelectObject(mem, bitmap)
            try:
                # Native GDI only, drawing into a memory DC, not the screen.
                gui.PatBlt(mem, 0, 0, 144, 80, con.BLACKNESS)
                gui.PatBlt(mem, 48, 18, 44, 27, con.WHITENESS)
                result = d.read_surface(mem, (12, 8, 112, 67))
                want = np.zeros((67, 112, 3), dtype='uint8')
                want[10:37, 36:80] = 255
                np.testing.assert_array_equal(want, result)
            finally:
                gui.SelectObject(mem, old)
                gui.DeleteObject(bitmap)
                gui.DeleteDC(mem)
                gui.ReleaseDC(dialog.w.hwnd, dc)

    def test_native_target_on_private_desktop(self):
        # Only hit-testing. No screen DC and no event injection.
        with Message() as dialog:
            dialog.score_setup('Yes')
            h = dialog.w.hwnd
            child = dialog.goal
            x, y, r, b = gui.GetWindowRect(child)
            xy = ((x + r) // 2, (y + b) // 2)
            layer = next(v for v in d.visible_layers() if v.hwnd == h)
            desk = d.Desktop.__new__(d.Desktop)
            desk.exclude = frozenset()
            with patch.object(d, 'require_interactive', require_private):
                self.assertEqual(desk._hit(xy, layer), (child, pid(child), (x, y, r, b)))
                desk.exclude = frozenset([pid(h)])
                with self.assertRaises(d.DesktopChanged):
                    desk._hit(xy, layer)
                desk.exclude = frozenset()
                stale = d.Layer(h, layer.owner + 1, layer.bounds)
                with self.assertRaises(d.DesktopChanged):
                    desk._hit(xy, stale)

    def test_native_mouse_packets_without_injection(self):
        desk = d.Desktop.__new__(d.Desktop)
        desk.rect = (-640, -160, 960, 540)
        calls = []
        target = d.Target((-420, -40), 1, d.Layer(123, 89, (-590, -120, -120, 110)), 74, 89, (0, 0, 1, 1))

        def intercept(count, events, sz):
            self.assertEqual(sz, 40 if struct.calcsize('P') == 8 else 28)
            self.assertTrue(all(e.type == 0 for e in events))
            calls.append([(e.mouse.flags, e.mouse.dx, e.mouse.dy) for e in events])
            return count

        # Install the no-input boundary first. This test cannot inject a real event.
        with (
            patch.object(d.user, 'SendInput', side_effect=intercept),
            patch.object(d, 'require_interactive', require_private),
            patch.object(d, '_held', return_value=False),
            patch.object(gui, 'GetCursorPos', return_value=target.xy),
        ):
            desk._move(target)
            self.assertEqual(calls, [[(0xC001, *d.input_xy(desk.rect, target.xy))]])
            with self.assertRaises(InterruptedError):
                desk._press(target, (220, 120), lambda: False)
            self.assertEqual(len(calls), 1)
            with patch.object(d, '_held', return_value=True):
                with self.assertRaises(d.DesktopChanged):
                    desk._press(target, (220, 120), lambda: True)
            with patch.object(gui, 'GetCursorPos', return_value=(100, 0)):
                with self.assertRaises(d.DesktopChanged):
                    desk._press(target, (220, 120), lambda: True)
            self.assertEqual(len(calls), 1)
            desk._press(target, (220, 120), lambda: True)
            self.assertEqual(calls[1], [(2, 0, 0), (4, 0, 0)])
            with patch.object(d.user, 'SendInput', side_effect=[1, 1]) as partial:
                with self.assertRaises(RuntimeError):
                    desk._press(target, (220, 120), lambda: True)
                self.assertEqual(partial.call_count, 2)
                count, events, _ = partial.call_args_list[-1].args
                self.assertEqual((count, events[0].mouse.flags), (1, 4))


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DesktopChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError('Desktop verification failed')
