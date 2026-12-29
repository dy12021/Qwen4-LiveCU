"""Re-read the original desktop at a higher spatial resolution, never a new screenshot.
Only visible pixels and the original instruction go back into Qwen. No UI labels, DOM,
control bounds, window titles or scored locations are used to choose a point.
"""

from dataclasses import replace
import re
import cv2
import numpy as np
from .window import Frame, clock
from .video import Observation, resized
from .policy import parse_xy
from .desktop import inside

# One compact board, up to four individual crops and a wider verification view.
# These embeddings belong to one visual observation and never cross frames.
DETAIL_LIMIT = 6


def matches_repeat(policy, c):
    """A repeat may veto an unrelated proposal, never supply or correct a point."""
    from .intent import is_repeat
    message = re.sub(r'[\s，。,.!！?？]', '', c.signal.preview.casefold())
    if not is_repeat(message) and message not in (
        'samebuttonaslasttime',
        'samebutton',
        'clickagain',
        'again',
        'dothatagain',
        '再点一次',
        '再点一下',
        '刚才那个',
        '还是那个',
        '上次那个',
        '同一个',
        '重复上次操作',
    ):
        return True
    with policy.lock:
        old = policy.last_target
    new = c.target
    return bool(
        old
        and new
        and old.layer == new.layer
        and old.monitor == new.monitor
        and old.child == new.child
        and old.owner == new.owner
        and old.bounds == new.bounds
        and max(abs(a - b) for a, b in zip(old.xy, new.xy)) <= 12
    )


def compact_axis(spans):
    """Preserve each interval at unit scale and shorten only the empty gaps."""
    out = {}
    end = 0
    offset = 0
    for i, (a, b) in sorted(enumerate(spans), key=lambda kv: kv[1][0]):
        if not out:
            offset = 12 - a
        elif a > end:
            offset -= max(0, a - end - 24)
        out[i] = a + offset
        end = max(b, end)
    return [out[i] for i in range(len(spans))], end + offset + 12


def compact_regions(frame):
    """Pack a few separate small windows. Never ask an obscured window to redraw."""
    ox, oy, w, h = frame.rect
    boxes = []
    for layer in frame.scene.layers:
        a, b, c, d = layer.bounds
        if a < ox or b < oy or c > ox + w or d > oy + h:
            continue
        u, v = c - a, d - b
        if not (128 <= u <= 1320 and 72 <= v <= 900 and 0.28 <= u / v <= 6.5 and u * v < 0.28 * w * h):
            continue
        # A surface behind another, a popup on top, or a masked panel is not
        # an independent view. Never put hidden backing pixels into the input.
        if any(
            frame.scene.at((a + int(u * i), b + int(v * j))) != layer
            for i in (0.15, 0.5, 0.85)
            for j in (0.15, 0.5, 0.85)
        ):
            continue
        src = a - ox, b - oy, c - ox, d - oy
        if any(
            max(src[0], q[0]) < min(src[2], q[2]) and max(src[1], q[1]) < min(src[3], q[3]) for q, _ in boxes
        ):
            continue
        sample = frame.bgr[src[1] : src[3] : 5, src[0] : src[2] : 5]
        if np.ptp(sample) < 26:
            continue
        boxes.append((src, layer))
        if len(boxes) > 4:
            return None
    if len(boxes) < 2:
        return None
    left, width = compact_axis([(q[0], q[2]) for q, _ in boxes])
    top, height = compact_axis([(q[1], q[3]) for q, _ in boxes])
    if width * height > 0.55 * w * h or width * height > 2_200_000:
        return None
    board = np.full((height, width, 3), 48, 'uint8')
    tiles = []
    for x, y, (src, layer) in zip(left, top, boxes):
        a, b, c, d = src
        rect = x, y, x + c - a, y + d - b
        board[y : rect[3], x : rect[2]] = frame.bgr[b:d, a:c]
        tiles.append((rect, src, layer))
    return board, tiles


def unpack(frame, tiles, point):
    for dst, src, layer in tiles:
        if inside(dst, point):
            xy = src[0] + point[0] - dst[0], src[1] + point[1] - dst[1]
            if frame.scene.at(frame.display(xy)) == layer:
                return xy
    return None


def detail_features(vision, observation, key, image):
    # Geometry and source frame uniquely determine a crop. Do not retain pixels,
    # control names, model decisions or permits in the feature cache.
    cache = observation.details
    if key in cache:
        return cache[key], 0.0, True
    anchor, ms = vision.encode(image)
    if len(cache) >= DETAIL_LIMIT:
        cache.pop(next(iter(cache)))
    cache[key] = anchor
    return anchor, ms, False


def prepare_regions(vision, observation, keep_going):
    """Use speech time to encode eligible details of this same observation.

    No detector or model coordinates are involved. The single action worker
    owns this cache. Yield to an endpoint or a new frame between each crop.
    """
    frame=observation.frame
    if frame.scene is None or max(frame.rect[2:]) <= 2048 or not keep_going():
        return 0
    pair=compact_regions(frame)
    if not pair:return 0
    board,tiles=pair
    detail_features(vision, observation, ('pack',tuple(tiles)),resized(board,1280))
    count=1
    for _,rect,_ in tiles:
        if not keep_going():break
        x,y,r,b=rect
        if crop_bounds(frame,((x+r)//2,(y+b)//2))!=rect:continue
        pixels=frame.bgr[y:b,x:r]
        if max(pixels.shape[:2])<=640:
            pixels=cv2.resize(pixels,None,fx=1.25,fy=1.25,interpolation=cv2.INTER_CUBIC)
        detail_features(vision,observation,('crop',rect),resized(pixels,960))
        count+=1
    return count


def read_regions(policy, vision, c, alive, board, tiles):
    frame = c.observation.frame
    h, w = board.shape[:2]
    view = Frame(board, frame.start, frame.end, (0, 0, w, h), 0, 0)
    anchor, ms, reused = detail_features(vision, c.observation, ('pack', tuple(tiles)), resized(board, 1280))
    if not alive():
        raise InterruptedError('No longer current')
    obs = Observation(view, anchor, ms, clock(), c.observation.serial)
    # The compact picture has its own coordinate system. Only a previous
    # confirmed click still on the same visible surface can be projected.
    with policy.lock:
        last = policy.last_target
    items = policy.items(obs, c.signal)
    if last and frame.scene.at(last.xy) == last.layer:
        for dst, src, layer in tiles:
            if layer == last.layer:
                x = dst[0] + last.xy[0] - layer.bounds[0]
                y = dst[1] + last.xy[1] - layer.bounds[1]
                if inside(dst, (x, y)):
                    prev = (min(999, round(x * 1000 / w)), min(999, round(y * 1000 / h)))
                    items.insert(
                        1, '\nLast confirmed click here: %d,%d. Use only for an explicit repeat.' % prev
                    )
                break
    turn = policy.q.user(items)
    ans = policy.q.infer(policy.head + turn, 16, c.tag, alive)
    if not alive() or ans.get('finish') == 'cancel':
        raise InterruptedError('Inference cancelled')
    pair = parse_xy(ans)
    point = unpack(frame, tiles, view.xy(pair)) if pair else None
    return point, dict(
        size=(w, h),
        regions=len(tiles),
        point=point,
        tokens=anchor.n,
        vision_ms=ms,
        cached=reused,
        model_ms=ans['ms'],
        reused_tokens=ans.get('reused',0),
    )


def crop_bounds(frame, point):
    if frame.scene is None or max(frame.rect[2:]) <= 1280:
        return None
    xy = frame.display(point)
    monitor = next((m for m in frame.scene.monitors if inside(m, xy)), None)
    if not monitor:
        return None
    layer = frame.scene.at(xy)
    ox, oy, w, h = frame.rect
    l, t, r, b = layer.bounds if layer else monitor
    # Full HD usually suffices unless the control is in a small dialog.
    if (
        len(frame.scene.monitors) == 1
        and max(w, h) <= 2048
        and w * h <= 2_621_440
        and (r - l) * (b - t) >= 0.16 * w * h
    ):
        return None
    if len(frame.scene.monitors) > 1:
        a, c, u, v = monitor
        cover = max(0, min(r, u) - max(l, a)) * max(0, min(b, v) - max(t, c))
        if layer is None or cover >= 0.8 * (u - a) * (v - c):
            # A tiny control can first be localized to its monitor alone. Re-read
            # that monitor without the aspect distortion of a wide desktop.
            return a - ox, c - oy, u - ox, v - oy
    l, t = max(0, l - ox), max(0, t - oy)
    r, b = min(w, r - ox), min(h, b - oy)
    if r - l < 64 or b - t < 36:
        return None
    x, y = point
    # Use only the visible desktop. For maximized apps, cap the second pass around
    # the global proposal, instead of re-encoding the same large screenshot.
    cw, ch = min(r - l, 1320), min(b - t, 900)
    left = max(l, min(r - cw, x - cw // 2))
    top = max(t, min(b - ch, y - ch // 2))
    if cw * ch >= w * h * 0.8:
        return None
    return left, top, left + cw, top + ch


def context_check(policy, vision, c, alive, rect, layer):
    """Read a small dialog with surrounding screen pixels and no dialogue hints.

    This view gets neither candidate coordinates nor the previous model answer.
    Its proposal has to land on the same window as both earlier observations.
    """
    frame = c.observation.frame
    x, y, r, b = rect
    pad = max(24, min(80, (r - x + b - y) // 12))
    l, t = max(0, x - pad), max(0, y - pad)
    u, v = min(frame.rect[2], r + pad), min(frame.rect[3], b + pad)
    if not alive():
        raise InterruptedError('No longer current')
    if (l, t, u, v) == rect:
        return None
    src = frame.bgr[t:v, l:u]
    # Use native scale and a wider field of view than the tight crop.
    board = Frame(src, frame.start, frame.end, (0, 0, u - l, v - t), 0, 0)
    anchor, ms, _ = detail_features(vision, c.observation, ('margin', l, t, u, v), src)
    if not alive():
        raise InterruptedError('No longer current')
    obs = Observation(board, anchor, ms, clock(), c.observation.serial)
    turn = policy.q.user(policy.items(obs, c.signal))
    result = policy.q.infer(policy.head + turn, 16, c.tag, alive)
    if not alive() or result.get('finish') == 'cancel':
        raise InterruptedError('Inference cancelled')
    guess = parse_xy(result)
    if guess:
        a, b = board.xy(guess)
        pt = l + a, t + b
        if inside(rect, pt) and frame.scene.at(frame.display(pt)) == layer:
            return pt
    return None


def shared_outline(bgr,rect,first,second):
    """Two readings can land on opposite sides of the text of one wide
    control. Only count this as agreement inside one closed pixel outline.
    Never return coordinates, expand a hit box, or read a control tree.
    """
    if not inside(rect,first) or not inside(rect,second):return False
    ax,ay=first
    bx,by=second
    if abs(ax-bx)>54 or abs(ay-by)>6:return False
    x=max(rect[0],min(ax,bx)-230)
    y=max(rect[1],min(ay,by)-62)
    r=min(rect[2],max(ax,bx)+230)
    b=min(rect[3],max(ay,by)+62)
    gray=cv2.cvtColor(bgr[y:b,x:r],cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,45,100)
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    match=False
    for contour in contours:
        l,t,w,h=cv2.boundingRect(contour)
        if not (22<=w<=250 and 15<=h<=60 and 1.3<=w/h<=10):continue
        if l<=0 or t<=0 or l+w>=r-x or t+h>=b-y:continue
        if cv2.contourArea(contour)<.86*(w-1)*(h-1):continue
        def inset(px,py):
            return cv2.pointPolygonTest(contour,(int(px-x),int(py-y)),True)>=3
        one,two=inset(ax,ay),inset(bx,by)
        if one!=two:return False
        if one and abs(ax-bx)<=.42*w and abs(ay-by)<=.25*h:
            match=True
    return match


def voted_label(signal):
    """Use only a corroborated piece of the user's sound, never a UI label."""
    if (signal.mode=='smart' and getattr(signal,'support',None) is not None
            and signal.detail.get('ambiguous_label')):
        return replace(signal,mode='direct',part=signal.support,support=None)
    return None


def window_side(signal):
    """A modifier of the window itself, never a side of a button or a label."""
    if signal.mode != 'smart' or signal.decision != 'target' or signal.detail.get('correction'):
        return None
    text = re.sub(r'[\s，。,.!！?？]', '', signal.preview)
    if len(re.findall('[左右]', text)) != 1:
        return None
    match = re.search(r'([左右])(?:边|侧|面)(?:的)?(?:那[个扇])?(?:对话框|窗口|弹窗|提示框)', text)
    return match[1] if match else None


def named_layer(side, tiles):
    """Two fully separated, side-by-side views. Return a layer, never a point."""
    if not side or len(tiles) != 2:
        return None
    (_, left, a), (_, right, b) = sorted(tiles, key=lambda tile: tile[1][0])
    if left[2] > right[0] or min(left[3], right[3]) <= max(left[1], right[1]):
        return None
    return a if side == '左' else b


def verify_region(policy, vision, c, still_needed=None):
    frame = c.observation.frame
    if frame.scene is None or c.signal.decision != 'target':
        return c
    if c.answer.get('finish') != 'stop' and c.point is None:
        return c
    if c.point is None:
        # A completed but unparseable numeric answer can request another look.
        # Neither number is consumed. Only a *new*, valid proposal from the
        # compact view AND a valid local confirmation can produce a coordinate.
        output = c.answer.get('output', '').strip().lower()
        if output not in ('none', '0,0', '(0,0)') and not re.fullmatch(r'[0-9]{1,3}[ \t]+[0-9]{1,3}', output):
            return c
    start = clock()

    def alive():
        return (
            policy.gate.valid(c.tag)
            and policy.version == c.history_version
            and (still_needed is None or still_needed())
        )

    if not alive():
        raise InterruptedError('No longer current')
    coarse = c.point
    packed = None
    layer = frame.scene.at(frame.display(coarse)) if coarse is not None else None
    with policy.lock:
        previous = policy.region_turn
    same_layer = previous and previous[0][2] == layer and layer is not None
    side = window_side(c.signal)
    conflict = False
    # Multi-turn context can favor the active window even after the user
    # explicitly names a different dialog. Show both windows together again.
    if side or ((not same_layer or c.signal.mode == 'text') and (coarse is None or max(frame.rect[2:]) > 2048)):
        pair = compact_regions(frame)
        if pair and (layer is None or any(tile[2] == layer for tile in pair[1])):
            if not alive():
                raise InterruptedError('No longer current')
            pt, packed = read_regions(policy, vision, c, alive, *pair)
            required = named_layer(side, pair[1])
            if required is not None:
                # Only discard contradictory windows. A left/right word cannot
                # invent a point. Recover only from an actual model proposal,
                # then require two independent views within that same window.
                chosen = frame.scene.at(frame.display(pt)) if pt is not None else None
                conflict = ((chosen is not None and chosen != required)
                            or (layer is not None and layer != required))
                if conflict:
                    packed['window_conflict'] = True
                    coarse = pt if chosen == required else coarse if layer == required else None
            if pt is not None and not conflict:
                coarse = pt

    label_signal = voted_label(c.signal)

    def unchanged():
        if conflict:
            info = dict(initial=c.point, point=None, packed=packed, agreement='window conflict',
                        elapsed_ms=round((clock() - start) * 1e3, 3))
            return replace(c, answer=dict(c.answer, focus=info), point=None, ready=clock(), region_turn=None)
        if label_signal is not None:
            # An ambiguous name cannot be authorized from a coarse point alone.
            return replace(c,point=None,ready=clock(),region_turn=None)
        if packed is None:
            return c
        info = dict(initial=c.point, point=c.point, packed=packed, elapsed_ms=round((clock() - start) * 1e3, 3))
        return replace(c, answer=dict(c.answer, focus=info), ready=clock())

    if coarse is None:
        return unchanged()
    rect = crop_bounds(frame, coarse)
    if rect is None:
        return unchanged()
    x, y, r, b = rect
    if label_signal is not None or conflict:
        # Let the complete utterance choose a window. The native label is
        # only allowed to locate an object within that same small window.
        chosen=frame.scene.at(frame.display(coarse))
        ox,oy=frame.rect[:2]
        if (chosen is None or (label_signal is not None and (r-x>900 or b-y>640))
                or chosen.bounds!=(x+ox,y+oy,r+ox,b+oy)):
            return unchanged()
    pixels = frame.bgr[y:b, x:r]
    view = Frame(pixels, frame.start, frame.end, (0, 0, r - x, b - y), 0, 0)
    if max(pixels.shape[:2]) <= 640:
        pixels = cv2.resize(pixels, None, fx=1.25, fy=1.25, interpolation=cv2.INTER_CUBIC)
    if not alive():
        raise InterruptedError('No longer current')
    anchor, ms, reused = detail_features(vision, c.observation, ('crop', rect), resized(pixels, 960))
    if not alive():
        raise InterruptedError('No longer current')
    obs = Observation(view, anchor, ms, clock(), c.observation.serial)
    turn = policy.q.user(policy.items(obs, label_signal or c.signal))
    # Never use desktop coordinates as crop-relative history. A local repeat
    # can refer to the last *committed* crop only if its region still matches.
    key = rect, frame.scene.monitors, frame.scene.at(frame.display(coarse))
    with policy.lock:
        previous = policy.region_turn
        history = previous[1] if not conflict and label_signal is None and previous and previous[0] == key else []
        parts = policy.head + history + turn
    ans = policy.q.infer(parts, 16, c.tag, alive)
    if not alive() or ans.get('finish') == 'cancel':
        raise InterruptedError('Inference cancelled')
    retry = bool(history) and ans.get('finish') == 'length'
    if retry:
        # Some mixed audio/text turns generate a truncated JSON object. Discard
        # it entirely. Reground the original instruction without the stale crop.
        ans = policy.q.infer(policy.head + turn, 16, c.tag, alive)
        if not alive() or ans.get('finish') == 'cancel':
            raise InterruptedError('Inference cancelled')
    pair = parse_xy(ans)
    point = None
    context = None
    agreement = 'window conflict' if conflict else None
    local_valid = False
    if pair:
        dx, dy = view.xy(pair)
        proposed = x + dx, y + dy
        monitor_crop = any(
            rect == (m[0] - frame.rect[0], m[1] - frame.rect[1], m[2] - frame.rect[0], m[3] - frame.rect[1])
            for m in frame.scene.monitors
        )
        found = frame.scene.at(frame.display(proposed))
        valid = inside(rect, proposed) and found is not None
        same = valid and found == frame.scene.at(frame.display(coarse))
        if label_signal is not None or conflict:
            # The full request can include both the wrong homophone and
            # "right", which is a window qualifier, not a button index.
            # Require agreement at two scales, no crop history or seed point.
            if label_signal is not None:
                agreement='unconfirmed name'
            if valid and same and not monitor_crop:
                local=replace(c,signal=label_signal) if label_signal is not None else c
                context=context_check(policy,vision,local,alive,rect,found)
                if context is not None and (max(abs(a-b) for a,b in zip(proposed,context))<=8
                                            or shared_outline(frame.bgr,rect,proposed,context)):
                    point=proposed
                    agreement='acoustic label' if label_signal is not None else 'window verified'
                    local_valid = label_signal is None
        elif valid and (monitor_crop or same):
            if abs(proposed[0] - coarse[0]) < 0.42 * (r - x) and abs(proposed[1] - coarse[1]) < 0.42 * (b - y):
                point = proposed
            elif same and not monitor_crop and r - x <= 900 and b - y <= 640:
                # The coarse guess is inconsistent. Do not accept it. Require a
                # separate reading to agree within 8 original pixels in both axes.
                context = context_check(policy, vision, c, alive, rect, found)
                if context is not None and max(abs(a - b) for a, b in zip(proposed, context)) <= 8:
                    point = proposed
            local_valid = point == proposed
            # Conversational corrections may transiently refer to two controls.
            # If the compact and tight views disagree, request a third view
            # on that same frame. Do not accept an isolated position.
            if (c.signal.mode == 'smart' and packed and packed.get('point') and same
                    and not monitor_crop and max(abs(a-b) for a,b in zip(proposed,coarse))>10):
                if context is None:
                    context = context_check(policy, vision, c, alive, rect, found)
                agreement = 'none'
                point = None
                if context is not None:
                    near_local=max(abs(a-b) for a,b in zip(proposed,context))<=10
                    near_packed=max(abs(a-b) for a,b in zip(coarse,context))<=10
                    if near_local:
                        point=proposed
                        agreement='local'
                    elif near_packed and inside(rect,coarse):
                        point=coarse
                        agreement='packed'
                    else:
                        local_box=shared_outline(frame.bgr,rect,proposed,context)
                        packed_box=shared_outline(frame.bgr,rect,coarse,context)
                        if local_box!=packed_box:
                            point=proposed if local_box else coarse
                            agreement='local outline' if local_box else 'packed outline'
                local_valid = point == proposed
    meta = dict(
        initial=c.point,
        crop=rect,
        context=context,
        point=point,
        raw=ans.get('output', ''),
        finish=ans.get('finish', ''),
        tokens=anchor.n,
        vision_ms=ms,
        model_ms=ans['ms'],
        elapsed_ms=round((clock() - start) * 1e3, 3),
    )
    meta.update(local_history=bool(history), retried=retry, cached=reused)
    if agreement is not None:meta['agreement']=agreement
    if packed is not None:
        meta['packed'] = packed
    local = (key, turn + [policy.q.history_reply(ans)]) if local_valid else None
    return replace(c, answer=dict(c.answer, focus=meta), point=point, ready=clock(), region_turn=local)
