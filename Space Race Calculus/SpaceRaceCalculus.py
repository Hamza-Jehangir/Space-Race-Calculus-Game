import os
import random
from datetime import datetime
import cv2
import numpy as np
import pygame
import sympy as sp

WIDTH, HEIGHT = 800, 600
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
YELLOW = (255, 255, 0)
BLUE = (70, 120, 240)
FPS = 30
MENU, GAME = 0, 1

BASE_PATH = os.path.dirname(os.path.abspath(__file__))
USA_FILES = ["UFootage1.mp4", "UFootage2.mp4", "UFootage3.mp4", "UFootage4.mp4", "UFootage5.mp4"]
CCCP_FILES = ["SFootage1.mp4", "SFootage2.mp4", "SFootage3.mp4", "SFootage4.mp4", "SFootage5.mp4"]
WRONG_SOUND_FILE = "metalGearAlert.mp3"
MENU_MUSIC_FILE = "Home-Odyssey-Resonance.mp3"
INGAME_MUSIC_FILE = "InGameMusic.mp3"
SCORES_LOG_FILE = "scores.txt"
HIGHSCORE_SOUND_FILE = "Tomb Raider Secret Discovered.mp3"


class VideoMonitor:
    def __init__(self, file_list, pos, size):
        self.file_list = [os.path.join(BASE_PATH, f) for f in file_list]
        self.pos = pos
        self.size = size
        self.cap = None
        self.is_video_working = False
        self.load_random_video()

    def load_random_video(self):
        if self.cap:
            self.cap.release()
        chosen_file = random.choice(self.file_list)
        self.cap = cv2.VideoCapture(chosen_file)
        self.is_video_working = self.cap.isOpened()

    def set_file_list(self, file_list):
        self.file_list = [os.path.join(BASE_PATH, f) for f in file_list]
        self.load_random_video()

    def get_frame(self):
        if not self.is_video_working:
            return pygame.Surface(self.size)
        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.load_random_video()
            ret, frame = self.cap.read()
            if not ret or frame is None:
                return pygame.Surface(self.size)
        frame = cv2.resize(frame, self.size)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = np.rot90(frame)
        frame = np.flipud(frame)
        return pygame.surfarray.make_surface(frame)

    def draw(self, surface):
        surface.blit(self.get_frame(), self.pos)


def generate_question(game_type):
    x = sp.Symbol("x")
    y = sp.Symbol("y")

    def clean_expr(expr):
        return (
            str(expr)
            .replace("**", "^")
            .replace("log", "ln")
            .replace("exp(x)", "e^x")
            .replace("exp(y)", "e^y")
        )

    def build_options(correct_str, wrong_pool):
        options = [correct_str]
        normalized_wrongs = []
        for w in wrong_pool:
            normalized_wrongs.append(w if isinstance(w, str) else clean_expr(w))

        random.shuffle(normalized_wrongs)
        for wrong in normalized_wrongs:
            if wrong != correct_str and wrong not in options:
                options.append(wrong)
            if len(options) == 4:
                break

        while len(options) < 4:
            filler = correct_str + random.choice([" + C", " - 1", " + 1"])
            if filler not in options:
                options.append(filler)
        random.shuffle(options)
        return options

    # -------------------------
    # Nominal: single-variable
    # -------------------------
    if game_type == "Nominal":
        band = random.choices(["easy", "medium", "hard"], weights=[45, 35, 20], k=1)[0]
        a = random.randint(2, 5)
        b = random.randint(1, 4)
        n = random.randint(2, 4)

        op = random.choice(["diff", "int"]) if band != "easy" else random.choice(["diff", "diff", "int"])
        template = random.choice(
            ["power", "sin_ax", "cos_ax", "poly_chain", "product_sin", "product_cos"]
            if band != "hard"
            else ["poly_times_sin", "product_trig", "rational", "poly_chain", "product_sin", "product_cos"]
        )

        if template == "power":
            func = a * x**n
        elif template == "sin_ax":
            func = sp.sin(a * x)
        elif template == "cos_ax":
            func = sp.cos(a * x)
        elif template == "poly_chain":
            func = (a * x + b) ** n
        elif template == "product_sin":
            func = x * sp.sin(a * x)
        elif template == "product_cos":
            func = x * sp.cos(a * x)
        elif template == "poly_times_sin":
            func = (a * x + b) ** n * sp.sin(x)
        elif template == "product_trig":
            func = sp.sin(a * x) * sp.cos(x)
        else:
            func = (x + 1) / (x**2 + 1)

        if op == "diff":
            ans = sp.diff(func, x)
            q_text = f"d/dx [ {clean_expr(func)} ]"
            wrong_pool = [-ans, ans * 2, ans / 2]

            # Add coherent "common mistake" distractors by template
            if template == "sin_ax":
                wrong_pool += [sp.cos(a * x), sp.sin(a * x)]
            elif template == "cos_ax":
                wrong_pool += [-sp.sin(a * x), sp.cos(a * x)]
            elif template == "poly_chain":
                wrong_pool += [n * (a * x + b) ** (n - 1), a * n * (a * x + b) ** (n - 1) * a]
            elif template == "power":
                wrong_pool += [a * n * x ** (n + 1), a * (n + 1) * x ** n]
            elif template == "product_sin":
                wrong_pool += [sp.sin(a * x) + x * sp.cos(a * x), sp.sin(a * x) + x * a * sp.sin(a * x)]
            elif template == "product_cos":
                wrong_pool += [sp.cos(a * x) - x * sp.sin(a * x), sp.cos(a * x) + x * (-sp.sin(a * x))]
        else:
            ans = sp.integrate(func, x)
            q_text = f"∫ [ {clean_expr(func)} ] dx"
            wrong_pool = [-ans, ans * 2, ans / 2]
            if template == "power":
                wrong_pool += [a * x ** (n + 1), a * n * x ** (n + 1), a * x ** (n - 1)]
            elif template in ["sin_ax", "cos_ax"]:
                wrong_pool += [ans * a, ans / a]
            elif template == "poly_chain":
                wrong_pool += [(a * x + b) ** (n + 1), (a * x + b) ** (n + 1) / (n + 1)]

        correct_str = clean_expr(ans)
        options = build_options(correct_str, wrong_pool)
        return q_text, options, correct_str

    # -------------------------
    # MVC: multivariable
    # -------------------------
    a = random.randint(2, 4)
    b = random.randint(1, 3)
    c = random.randint(1, 3)
    mvc_type = random.choice(["partial_x", "partial_y", "gradient", "double_int"])

    if mvc_type == "partial_x":
        f = a * x**2 * y + b * y**2 + sp.sin(c * x * y)
        ans = sp.diff(f, x)
        q_text = f"∂/∂x [ {clean_expr(f)} ]"
        correct_str = clean_expr(ans)
        wrong_pool = [sp.diff(f, y), -ans, ans + 1, ans * 2]
    elif mvc_type == "partial_y":
        f = a * x * y**2 + b * x**2 + sp.cos(c * x * y)
        ans = sp.diff(f, y)
        q_text = f"∂/∂y [ {clean_expr(f)} ]"
        correct_str = clean_expr(ans)
        wrong_pool = [sp.diff(f, x), -ans, ans + x, ans * 2]
    elif mvc_type == "gradient":
        f = a * x**2 + b * x * y + c * y**2
        dfx = clean_expr(sp.diff(f, x))
        dfy = clean_expr(sp.diff(f, y))
        q_text = f"∇f for f(x,y) = {clean_expr(f)}"
        correct_str = f"<{dfx}, {dfy}>"
        wrong_pool = [
            f"<{dfy}, {dfx}>",
            f"<{clean_expr(-sp.diff(f, x))}, {clean_expr(-sp.diff(f, y))}>",
            f"<{clean_expr(sp.diff(f, x) + 1)}, {dfy}>",
            f"<{dfx}, {clean_expr(sp.diff(f, y) + 1)}>",
        ]
    else:
        f = a * x + b * y + c * x * y
        ans = sp.integrate(sp.integrate(f, (x, 0, 1)), (y, 0, 1))
        q_text = f"∫0->1 ∫0->1 [ {clean_expr(f)} ] dx dy"
        correct_str = clean_expr(ans)
        wrong_pool = [ans + 1, ans - 1, ans * 2, ans / 2]

    options = build_options(correct_str, wrong_pool)
    return q_text, options, correct_str


def draw_button(surface, rect, text, font, selected=False):
    color = BLUE if selected else WHITE
    text_surf = font.render(text, True, color)
    surface.blit(text_surf, (rect.x, rect.y))
    underline_y = rect.y + rect.height - 6
    pygame.draw.line(surface, color, (rect.x, underline_y), (rect.x + rect.width, underline_y), 3)


def draw_pixel_flag(surface, side, x, y, scale=6):
    if side == "USA":
        # Pixel-art style US flag (13 rows x 19 cols)
        rows, cols = 13, 19
        stripe_red = (178, 34, 52)
        stripe_white = (255, 255, 255)
        blue_field = (60, 59, 110)
        star_white = (255, 255, 255)

        for r in range(rows):
            color = stripe_red if r % 2 == 0 else stripe_white
            for c in range(cols):
                pygame.draw.rect(surface, color, (x + c * scale, y + r * scale, scale, scale))

        # Canton (upper-left blue rectangle)
        for r in range(7):
            for c in range(8):
                pygame.draw.rect(surface, blue_field, (x + c * scale, y + r * scale, scale, scale))

        # Simplified stars as white pixels
        star_points = [(1, 1), (3, 1), (5, 1), (2, 3), (4, 3), (1, 5), (3, 5), (5, 5)]
        for c, r in star_points:
            pygame.draw.rect(surface, star_white, (x + c * scale, y + r * scale, scale, scale))

    else:
        # Pixel-art style USSR flag
        rows, cols = 13, 19
        soviet_red = (204, 0, 0)
        soviet_yellow = (255, 215, 0)

        for r in range(rows):
            for c in range(cols):
                pygame.draw.rect(surface, soviet_red, (x + c * scale, y + r * scale, scale, scale))

        # Simple hammer/sickle inspired mark + star
        emblem_pixels = [(2, 2), (3, 2), (4, 2), (2, 3), (3, 4), (4, 5), (5, 6), (4, 6), (3, 6), (2, 6)]
        for c, r in emblem_pixels:
            pygame.draw.rect(surface, soviet_yellow, (x + c * scale, y + r * scale, scale, scale))
        pygame.draw.rect(surface, soviet_yellow, (x + 6 * scale, y + 1 * scale, scale, scale))


pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Space Race Calculus")

def load_pixel_font(size):
    # If you add a pixel TTF later, drop it next to this script with one of these names.
    for fname in ["Minecraft.ttf", "PressStart2P-Regular.ttf", "PixelOperator.ttf", "pixel.ttf", "8bit.ttf"]:
        path = os.path.join(BASE_PATH, fname)
        if os.path.exists(path):
            try:
                return pygame.font.Font(path, size)
            except OSError:
                pass
    # Fallback: pick a crisp monospace that exists on most Windows installs.
    return pygame.font.SysFont(["Consolas", "Cascadia Mono", "Courier New"], size)

font = load_pixel_font(24)
small_font = load_pixel_font(20)
math_font = pygame.font.SysFont(["Cambria Math", "Segoe UI Symbol", "DejaVu Sans", "Arial Unicode MS"], 26)
clock = pygame.time.Clock()


MATH_SYMBOL_CHARS = {"∫", "∂", "∇", "→"}


def blit_mixed_font_text(surface, text, x, y, primary_font, symbol_font, color):
    # Render most text with the pixel font, but swap in a Unicode-capable font
    # for calculus symbols so they don't show as tofu squares.
    cursor_x = x
    buf = ""
    buf_font = primary_font

    def flush():
        nonlocal cursor_x, buf, buf_font
        if not buf:
            return
        surf = buf_font.render(buf, True, color)
        surface.blit(surf, (cursor_x, y))
        cursor_x += surf.get_width()
        buf = ""

    for ch in text:
        ch_font = symbol_font if ch in MATH_SYMBOL_CHARS else primary_font
        if ch_font is not buf_font:
            flush()
            buf_font = ch_font
        buf += ch
    flush()

wrong_sound = None
menu_music_ok = False
highscore_sound = None
ingame_music_ok = False
current_music_key = None
try:
    pygame.mixer.init()
    wrong_sound_path = os.path.join(BASE_PATH, WRONG_SOUND_FILE)
    if os.path.exists(wrong_sound_path):
        wrong_sound = pygame.mixer.Sound(wrong_sound_path)
    menu_music_path = os.path.join(BASE_PATH, MENU_MUSIC_FILE)
    if os.path.exists(menu_music_path):
        menu_music_ok = True
    ingame_music_path = os.path.join(BASE_PATH, INGAME_MUSIC_FILE)
    if os.path.exists(ingame_music_path):
        ingame_music_ok = True
    highscore_sound_path = os.path.join(BASE_PATH, HIGHSCORE_SOUND_FILE)
    if os.path.exists(highscore_sound_path):
        highscore_sound = pygame.mixer.Sound(highscore_sound_path)
except pygame.error:
    wrong_sound = None
    menu_music_ok = False
    highscore_sound = None
    ingame_music_ok = False
    current_music_key = None

default_files = USA_FILES + CCCP_FILES
monitors = [VideoMonitor(default_files, (0, 0), (250, 300)), VideoMonitor(default_files, (0, 300), (250, 300)), VideoMonitor(default_files, (550, 0), (250, 300)), VideoMonitor(default_files, (550, 300), (250, 300)),]

state = MENU
score = 0
selected_type = "Nominal"
difficulty_options = [30, 60, 120, 240]
selected_difficulty_idx = 2
selected_side = "USA"
endless_mode = False
question, options, correct = generate_question(selected_type)
start_ticks = 0

option_rects = [pygame.Rect(120, 340 + (i * 55), 560, 45) for i in range(4)]
start_btn = pygame.Rect(285, 180, 230, 50)
type_btn = pygame.Rect(285, 250, 230, 50)
difficulty_btn = pygame.Rect(285, 320, 230, 50)
side_btn = pygame.Rect(285, 390, 230, 50)
endless_btn = pygame.Rect(285, 460, 230, 50)


def apply_side_to_monitors(side):
    files = USA_FILES if side == "USA" else CCCP_FILES
    for monitor in monitors:
        monitor.set_file_list(files)

def log_score(final_score, difficulty_seconds):
    try:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"{final_score} {difficulty_seconds}s {ts}\n"
        with open(os.path.join(BASE_PATH, SCORES_LOG_FILE), "a", encoding="utf-8") as f:
            f.write(line)
    except OSError:
        pass


def read_high_score():
    try:
        path = os.path.join(BASE_PATH, SCORES_LOG_FILE)
        if not os.path.exists(path):
            return None
        best = None
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                parts = raw.strip().split()
                if not parts:
                    continue
                try:
                    s = int(parts[0])
                except ValueError:
                    continue
                best = s if best is None else max(best, s)
        return best
    except OSError:
        return None


def play_music(key):
    global current_music_key
    if current_music_key == key:
        return
    if not pygame.mixer.get_init():
        return
    if key == "menu" and not menu_music_ok:
        return
    if key == "game" and not ingame_music_ok:
        return
    try:
        fname = MENU_MUSIC_FILE if key == "menu" else INGAME_MUSIC_FILE
        path = os.path.join(BASE_PATH, fname)
        pygame.mixer.music.load(path)
        pygame.mixer.music.play(-1)
        current_music_key = key
    except pygame.error:
        current_music_key = None


def begin_game(endless=False):
    global state, score, question, options, correct, start_ticks, endless_mode
    endless_mode = endless
    state = GAME
    score = 0
    start_ticks = pygame.time.get_ticks()
    question, options, correct = generate_question(selected_type)
    play_music("game")


running = True
while running:
    screen.fill(BLACK)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.MOUSEBUTTONDOWN:
            if state == MENU:
                if start_btn.collidepoint(event.pos):
                    begin_game(endless=False)
                elif type_btn.collidepoint(event.pos):
                    selected_type = "MVC" if selected_type == "Nominal" else "Nominal"
                elif difficulty_btn.collidepoint(event.pos):
                    selected_difficulty_idx = (selected_difficulty_idx + 1) % len(difficulty_options)
                elif side_btn.collidepoint(event.pos):
                    selected_side = "CCCP" if selected_side == "USA" else "USA"
                    apply_side_to_monitors(selected_side)
                elif endless_btn.collidepoint(event.pos):
                    begin_game(endless=True)
            elif state == GAME:
                for i, rect in enumerate(option_rects):
                    if rect.collidepoint(event.pos):
                        if options[i] == correct:
                            score += 1
                        else:
                            score -= 1
                            if wrong_sound is not None:
                                wrong_sound.play()
                        question, options, correct = generate_question(selected_type)
                        break

        if event.type == pygame.KEYDOWN and state == GAME and event.key == pygame.K_ESCAPE:
            state = MENU
            play_music("menu")

    if state == MENU:
        play_music("menu")
        for monitor in monitors:
            monitor.draw(screen)
        title = font.render("SPACE RACE CALCULUS", True, WHITE)
        screen.blit(title, (WIDTH // 2 - title.get_width() // 2, 95))
        draw_button(screen, start_btn, "START", small_font)
        draw_button(screen, type_btn, f"Type: {selected_type}", small_font)
        draw_button(screen, difficulty_btn, f"Difficulty: {difficulty_options[selected_difficulty_idx]}s", small_font)
        draw_button(screen, side_btn, f"Side Select: {selected_side}", small_font)
        draw_button(screen, endless_btn, "ENDLESS MODE", small_font)
    else:
        if not endless_mode:
            total_time = difficulty_options[selected_difficulty_idx]
            time_left = max(0, total_time - (pygame.time.get_ticks() - start_ticks) / 1000)
            pygame.draw.rect(screen, YELLOW, (0, 0, (time_left / total_time) * WIDTH, 8))
            if time_left <= 0:
                prev_best = read_high_score()
                is_new_high = prev_best is None or score > prev_best
                if is_new_high and highscore_sound is not None:
                    try:
                        highscore_sound.play()
                    except pygame.error:
                        pass
                log_score(score, total_time)
                state = MENU
                play_music("menu")
                continue
        else:
            endless_label = small_font.render("ENDLESS MODE", True, YELLOW)
            screen.blit(endless_label, (WIDTH // 2 - endless_label.get_width() // 2, 12))

        q_text = f"Solve: {question}"
        q_width = font.size(q_text)[0]
        qx = WIDTH // 2 - q_width // 2
        blit_mixed_font_text(screen, q_text, qx, 150, font, math_font, WHITE)

        for i, rect in enumerate(option_rects):
            pygame.draw.rect(screen, WHITE, rect, 2, border_radius=5)
            screen.blit(font.render(options[i], True, WHITE), (rect.x + 10, rect.y + 10))

        screen.blit(font.render(f"Score: {score}", True, WHITE), (650, 40))
        draw_pixel_flag(screen, selected_side, 20, 40, scale=5)
        menu_hint = small_font.render("Press ESC for menu", True, WHITE)
        screen.blit(menu_hint, (20, 20))

    pygame.display.flip()
    clock.tick(FPS)

for monitor in monitors:
    if monitor.cap:
        monitor.cap.release()
pygame.quit()