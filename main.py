"""Gesture Synth: play notes by pinching your thumb to a fingertip.
 
Install:  pip install mediapipe opencv-python sounddevice numpy pygame
Keys:     F fullscreen, S skeleton, N numbers, C chords,
          T theme, up/down volume, left/right reverb, comma/period echo, Esc quit
"""
import math, os, random, sys, time, urllib.request
import cv2
import mediapipe as mp
import numpy as np
import pygame
import sounddevice as sd
 
if sys.platform == "win32":  # stop Windows from blur-scaling the window on 4K
    import ctypes
    ctypes.windll.user32.SetProcessDPIAware()
 
MODEL = "hand_landmarker.task"
if not os.path.exists(MODEL):
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task", MODEL)
 
LINKS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),
         (11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
 
# ---------------- Sound ----------------
FS = 44100
NAMES = ["C", "D", "E", "F", "G", "A", "B", "C"]
BASE = np.array([261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25])
FREQS = np.array([BASE / 2, BASE, BASE * 2])
 
# chord shapes as semitones above C
SHAPES = {"C": (0, 4, 7), "Dm": (2, 5, 9), "Em": (4, 7, 11), "F": (5, 9, 12),
          "G": (7, 11, 14), "Am": (9, 12, 16), "D": (2, 6, 9), "E": (4, 8, 11),
          "A": (9, 13, 16), "Bm": (11, 14, 18), "B7": (11, 15, 18, 21)}
MODES = ["Notes", "Major chords", "Minor chords"]
# left pinches, right pinches, left index down, right index down
SETS = {1: ["C", "Dm", "Em", "F", "G", "Am", "D", "E", "A", "Bm"],
        2: ["Am", "Bm", "C", "D", "Dm", "Em", "F", "G", "E", "B7"]}
target = np.zeros((3, 10))
gains = np.zeros((3, 10))
phase = np.zeros((3, 10, 4))   # up to 4 tones per key
settings = {"Volume": 0.7, "Echo": 0.35, "Reverb": 0.4}
 
 
class Delay:
    """A ring buffer used to build both the echo and the reverb."""
    def __init__(self, length):
        self.buf, self.pos = np.zeros(length), 0
 
    def process(self, x, feedback, allpass=False):
        out = np.empty_like(x)
        size = len(self.buf)
        for start in range(0, len(x), size):
            part = x[start:start + size]
            idx = (self.pos + np.arange(len(part))) % size
            old = self.buf[idx]
            if allpass:
                new = part + feedback * old
                out[start:start + size] = old - feedback * new
            else:
                new = part + feedback * old
                out[start:start + size] = old
            self.buf[idx] = new
            self.pos = (self.pos + len(part)) % size
        return out
 
 
echo = Delay(int(FS * 0.32))
combs = [Delay(n) for n in (1557, 1617, 1491, 1422)]
allpasses = [Delay(n) for n in (556, 641)]
 
 
def audio_callback(outdata, frames, time_info, status):
    n = np.arange(1, frames + 1)
    dry = np.zeros(frames)
    for i in zip(*np.nonzero((target > 0) | (gains > 0))):
        fade = 0.015 if target[i] > gains[i] else 0.25   # fast attack, soft release
        limit = n / (fade * FS)
        g = gains[i] + np.clip(target[i] - gains[i], -limit, limit)
        octave, k = i
        mode = show["Chords"]
        if mode:
            tones = [261.63 * 2 ** (octave - 1 + st / 12) for st in SHAPES[SETS[mode][k]]]
        elif k < 8:
            tones = [FREQS[i]]
        else:
            gains[i] = 0   # notes mode has only eight keys
            continue
        for v, f in enumerate(tones):
            p = phase[octave, k, v] + 2 * np.pi * f / FS * n
            wave = sum(np.sin(h * p) / h for h in range(1, 6))
            dry += 0.14 / math.sqrt(len(tones)) * g * wave
            phase[octave, k, v] = p[-1] % (2 * np.pi)
        gains[i] = g[-1]
 
    echoed = dry + settings["Echo"] * echo.process(dry, 0.45)
    wet = sum(c.process(echoed, 0.82) for c in combs) / 4
    for a in allpasses:
        wet = a.process(wet, 0.5, allpass=True)
    mix = echoed + settings["Reverb"] * wet
    outdata[:, 0] = np.tanh(mix * settings["Volume"])   # gentle limiter
 
 
# ---------------- Look ----------------
W, VIDEO_H, H = 1600, 900, 1030
NIGHT, PANEL = (20, 8, 40), (32, 14, 60)
PINK, CYAN, WHITE, DIM = (255, 45, 170), (40, 230, 255), (245, 240, 255), (130, 105, 170)
THEMES = [  # background, panel, accent 1, accent 2, grid, camera tint
    ((24, 20, 34), (34, 29, 48), (190, 100, 160), (120, 185, 200), (120, 110, 140), (0.82, 0.76, 0.9, 0)),
    ((34, 23, 24), (48, 33, 33), (195, 115, 90), (215, 185, 125), (145, 115, 108), (0.92, 0.82, 0.77, 0)),
    ((16, 16, 16), (24, 24, 24), (90, 90, 90), (220, 220, 220), (70, 70, 70), (0.82, 0.76, 0.9, 0)),
]
theme, TINT = 0, THEMES[0][5]
NOTE_COLOURS = [(220, 110, 130), (220, 145, 105), (220, 195, 110), (145, 200, 130),
                (100, 195, 175), (105, 170, 215), (145, 140, 215), (190, 125, 210), (225, 130, 180), (170, 185, 110)]
MINIMAL = 2
 
 
def note_colour(k):
    return (215, 215, 215) if theme == MINIMAL else NOTE_COLOURS[k]
 
pygame.init()
pygame.display.set_caption("Gesture Synth")
desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
scale = min(desk_w * 0.85 / W, desk_h * 0.85 / H)
window_size = (int(W * scale), int(H * scale))
pygame.display.set_mode(window_size, pygame.RESIZABLE)
canvas = pygame.Surface((W, H))
glow = pygame.Surface((W // 4, H // 4))
 
 
def font(size):
    return pygame.font.SysFont("futura,centurygothic,trebuchetms", size, bold=True)
 
 
BIG, MID, SMALL = font(54), font(28), font(19)
 
 
def text(surface, message, f, colour, **where):
    image = f.render(message, True, colour)
    surface.blit(image, image.get_rect(**where))
 
 
def neon_line(a, b, colour, width=3):
    pygame.draw.line(canvas, colour, a, b, width)
    pygame.draw.line(glow, colour, (a[0] / 4, a[1] / 4), (b[0] / 4, b[1] / 4), width)
 
 
def neon_circle(pos, radius, colour, width=0):
    pygame.draw.circle(canvas, colour, pos, radius, width)
    pygame.draw.circle(glow, colour, (pos[0] / 4, pos[1] / 4), radius / 3, 0)
 
 
particles = []   # [x, y, vx, vy, life, colour]
 
 
def burst(pos, colour, amount, speed):
    for _ in range(0 if theme == MINIMAL else amount):
        angle, v = random.uniform(0, math.tau), random.uniform(speed / 3, speed)
        particles.append([*pos, math.cos(angle) * v, math.sin(angle) * v, 1.0, colour])
 
 
# ---------------- Controls ----------------
show = {"Skeleton": True, "Numbers": False, "Chords": 0}
sliders = {name: pygame.Rect(80 + i * 520, 20, 400, 14) for i, name in enumerate(settings)}
buttons = {name: pygame.Rect(x, 772, 112, 112)
           for name, x in zip([*show, "Theme"], (16, 140, W - 252, W - 128))}
fullscreen, dragging = False, None
holds = {}      # (control type, hand) -> [control name, start time, already pressed]
progress = {}   # button name -> how far through a press
 
 
def hold(key, name, seconds):
    """How long a fingertip has rested on a control, from 0 to 1."""
    if name is None:
        holds.pop(key, None)
        return 0
    if key not in holds or holds[key][0] != name:
        holds[key] = [name, time.monotonic(), False]
    return min((time.monotonic() - holds[key][1]) / seconds, 1)
 
 
def toggle(name):
    global fullscreen, window_size, theme, NIGHT, PANEL, PINK, CYAN, DIM, TINT
    if name == "Theme":
        theme = (theme + 1) % len(THEMES)
        NIGHT, PANEL, PINK, CYAN, DIM, TINT = THEMES[theme]
        return
    if name == "Chords":
        show[name] = (show[name] + 1) % len(MODES)
        return
    if name != "Fullscreen":
        show[name] = not show[name]
        return
    fullscreen = not fullscreen
    if fullscreen:
        window_size = pygame.display.get_surface().get_size()
        pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    else:
        pygame.display.set_mode(window_size, pygame.RESIZABLE)
 
 
def nudge(name, amount):
    settings[name] = min(max(settings[name] + amount, 0), 1)
 
 
def view_rect():
    """Where the canvas sits in the window, keeping its proportions."""
    sw, sh = pygame.display.get_surface().get_size()
    s = min(sw / W, sh / H)
    return pygame.Rect((sw - int(W * s)) // 2, (sh - int(H * s)) // 2, int(W * s), int(H * s))
 
 
def handle_events():
    global dragging
    keys = {pygame.K_t: lambda: toggle("Theme"), pygame.K_f: lambda: toggle("Fullscreen"), pygame.K_s: lambda: toggle("Skeleton"),
            pygame.K_n: lambda: toggle("Numbers"), pygame.K_c: lambda: toggle("Chords"),
            pygame.K_UP: lambda: nudge("Volume", 0.05), pygame.K_DOWN: lambda: nudge("Volume", -0.05),
            pygame.K_RIGHT: lambda: nudge("Reverb", 0.05), pygame.K_LEFT: lambda: nudge("Reverb", -0.05),
            pygame.K_PERIOD: lambda: nudge("Echo", 0.05), pygame.K_COMMA: lambda: nudge("Echo", -0.05)}
    for e in pygame.event.get():
        if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
            return False
        if e.type == pygame.KEYDOWN and e.key in keys:
            keys[e.key]()
        if e.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION, pygame.MOUSEBUTTONUP):
            view = view_rect()
            pos = ((e.pos[0] - view.x) * W / view.w, (e.pos[1] - view.y) * H / view.h)
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                dragging = next((n for n, r in sliders.items() if r.inflate(40, 60).collidepoint(pos)), None)
                for name, r in buttons.items():
                    if r.collidepoint(pos):
                        toggle(name)
            if e.type == pygame.MOUSEBUTTONUP:
                dragging = None
            elif dragging:
                r = sliders[dragging]
                settings[dragging] = min(max((pos[0] - r.x) / r.w, 0), 1)
    return True
 
 
def draw_panel():
    pygame.draw.rect(canvas, PANEL, (0, VIDEO_H, W, H - VIDEO_H))
    neon_line((0, VIDEO_H), (W, VIDEO_H), PINK, 4)
    if theme != MINIMAL:
        text(canvas, "PINCH SYNTH", BIG, PINK, topleft=(33, 923))
    text(canvas, "PINCH SYNTH", BIG, CYAN, topleft=(30, 920))
    mode = show["Chords"]
    order = [8, 0, 1, 2, 3, 4, 5, 6, 7, 9] if mode else range(8)
    for slot, k in enumerate(order):
        r = pygame.Rect(720 + slot * 78 + (20 if slot >= len(order) // 2 else 0), 937, 68, 56)
        on = target[:, k].any()
        colour = note_colour(k)
        pygame.draw.rect(canvas, colour if on else NIGHT, r, border_radius=6)
        pygame.draw.rect(canvas, colour, r, 2, border_radius=6)
        text(canvas, SETS[mode][k] if mode else NAMES[k], MID, NIGHT if on else WHITE, center=r.center)
 
 
def draw_controls():
    """Sliders and buttons drawn over the camera picture."""
    for name, r in sliders.items():
        text(canvas, f"{name} {settings[name]:.0%}", SMALL, WHITE, topleft=(r.x, r.bottom + 12))
        pygame.draw.rect(canvas, NIGHT, r, border_radius=7)
        pygame.draw.rect(canvas, CYAN, (r.x, r.y, r.w * settings[name], r.h), border_radius=7)
        neon_circle((r.x + r.w * settings[name], r.centery), 17, WHITE)
    for name, r in buttons.items():
        on = show.get(name, False)
        pygame.draw.rect(canvas, PINK if on else NIGHT, r, border_radius=10)
        pygame.draw.rect(canvas, PINK, r, 3, border_radius=10)
        if name in progress:
            pygame.draw.rect(canvas, CYAN, (r.x, r.bottom - 10, r.w * progress[name], 10))
        words = (MODES[show[name]] if name == "Chords" else name).split()
        for n, word in enumerate(words):
            y = r.centery + (n - (len(words) - 1) / 2) * 24
            text(canvas, word, SMALL, WHITE, center=(r.centerx, y))
 
 
# ---------------- Main loop ----------------
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit("No camera found. Check it is connected and that access is allowed.")
 
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_hands=2)
    stream = sd.OutputStream(samplerate=FS, channels=1, blocksize=512, callback=audio_callback)
 
    with vision.HandLandmarker.create_from_options(options) as detector, stream:
        while handle_events():
            ok, frame = cap.read()
            if not ok:
                print("The camera stopped sending frames.")
                break
            # crop to 16:9 so the picture is never stretched
            fh, fw = frame.shape[:2]
            cw, ch = min(fw, fh * 16 // 9), min(fh, fw * 9 // 16)
            x0, y0 = (fw - cw) // 2, (fh - ch) // 2
            frame = cv2.flip(frame[y0:y0 + ch, x0:x0 + cw], 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(image, time.monotonic_ns() // 1_000_000)
 
            tinted = cv2.multiply(cv2.resize(rgb if theme != MINIMAL else cv2.cvtColor(
                cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB), (W, VIDEO_H)), TINT)
            canvas.blit(pygame.image.frombuffer(tinted.tobytes(), (W, VIDEO_H), "RGB"), (0, 0))
            glow.fill((0, 0, 0))
 
            for i, y in enumerate((0, 300, 600)):
                if y:
                    neon_line((0, y), (W, y), DIM, 2)
                text(canvas, f"Octave {5 - i}", SMALL, CYAN, topright=(W - 16, y + (100 if y == 0 else 12)))
 
            playing = np.zeros((3, 10))
            progress.clear()
            seen = set()
            for hand, side in zip(result.hand_landmarks, result.handedness):
                pts = [(int(p.x * W), int(p.y * VIDEO_H)) for p in hand]
                if show["Skeleton"]:
                    for a, b in LINKS:
                        neon_line(pts[a], pts[b], CYAN)
                    for p in pts:
                        neon_circle(p, 6, PINK)
                if show["Numbers"]:
                    for i, (x, y) in enumerate(pts):
                        text(canvas, str(i), SMALL, WHITE, bottomleft=(x + 8, y - 4))
 
                label = side[0].category_name
                seen.add(label)
                tips = (pts[8], pts[4])   # index and thumb both work controls
                # resting a fingertip on a button presses it once
                name, tip = next(((n, t) for t in tips for n, r in buttons.items()
                                  if r.collidepoint(t)), (None, None))
                amount = hold(("button", label), name, 0.6)
                if name:
                    neon_circle(tip, 18, WHITE, 3)
                    progress[name] = amount
                    if amount >= 1 and not holds[("button", label)][2]:
                        holds[("button", label)][2] = True
                        toggle(name)
                # resting on a slider, then moving sideways, adjusts it
                slider, tip = next(((n, t) for t in tips for n, r in sliders.items()
                                    if r.inflate(60, 90).collidepoint(t)), (None, None))
                ready = hold(("slider", label), slider, 0.25) >= 1
                if slider:
                    neon_circle(tip, 18, WHITE, 3)
                    if ready:
                        r = sliders[slider]
                        settings[slider] = min(max((tip[0] - r.x) / r.w, 0), 1)
                if name or slider:
                    continue   # no notes while using a control
 
                octave = min(max(int((1 - pts[4][1] / VIDEO_H) * 3), 0), 2)
                size = math.dist(pts[0], pts[9])
                left = label == "Right"   # swapped: MediaPipe reads these hands the other way round
                notes = {20: 0, 16: 1, 12: 2, 8: 3} if left else {8: 4, 12: 5, 16: 6, 20: 7}
 
                for finger, k in notes.items():
                    colour = note_colour(k)
                    neon_circle(pts[finger], 11, colour, 3)
                    limit = 0.35 if target[:, k].any() else 0.25
                    if math.dist(pts[4], pts[finger]) < limit * size:
                        playing[octave, k] = 1
                        mid = ((pts[4][0] + pts[finger][0]) // 2, (pts[4][1] + pts[finger][1]) // 2)
                        if not target[octave, k]:
                            burst(mid, colour, 10, 6)
                        neon_circle(mid, 14, colour)
                        text(canvas, SETS[show["Chords"]][k] if show["Chords"] else f"{NAMES[k]}{octave + 3 + (k == 7)}", BIG, colour,
                             midtop=(mid[0], mid[1] + 30))
                # little finger down, other three up, thumb clear: two extra chords
                reach = lambda tip: math.dist(pts[0], pts[tip]) / math.dist(pts[0], pts[tip - 2])
                curled = (show["Chords"] and reach(20) < 1.05
                          and reach(8) > 1.15 and reach(12) > 1.15
                          and reach(16) > 1.05   # ring finger tends to bend along with it
                          and math.dist(pts[4], pts[20]) > 0.5 * size)
                if hold(("curl", label), "down" if curled else None, 0.12) >= 1:
                    k = 8 if left else 9
                    playing[octave, k] = 1
                    if not target[octave, k]:
                        burst(pts[20], note_colour(k), 10, 6)
                    text(canvas, SETS[show["Chords"]][k], BIG, note_colour(k),
                         midtop=(pts[20][0], pts[20][1] + 30))
            target[:] = playing
            for key in [k for k in holds if k[1] not in seen]:
                del holds[key]
 
            for p in particles:
                p[0] += p[2]
                p[1] += p[3]
                p[3] += 0.25
                p[4] -= 0.06
                if p[4] > 0:
                    neon_circle((p[0], p[1]), max(1, 4 * p[4]), p[5])
            particles[:] = [p for p in particles if p[4] > 0]
 
            draw_controls()
            draw_panel()
            soft = pygame.transform.smoothscale(glow, (W // 12, H // 12))   # blur
            soft.fill((80, 80, 80), special_flags=pygame.BLEND_RGB_MULT)   # glow strength
            if theme != MINIMAL:
                canvas.blit(pygame.transform.smoothscale(soft, (W, H)), (0, 0),
                            special_flags=pygame.BLEND_RGB_ADD)
 
            screen = pygame.display.get_surface()
            view = view_rect()
            screen.fill(NIGHT)
            screen.blit(pygame.transform.smoothscale(canvas, view.size), view.topleft)
            pygame.display.flip()
 
    cap.release()
    pygame.quit()
 
 
if __name__ == "__main__":
    main()
 