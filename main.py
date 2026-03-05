"""
main.py — Entry point for the AI gym trainer.

Flow:
  1. Greeting + streak notice
  2. Popup menu — pick workout + target reps (voice or click)
  3. Run workout, accumulate reps
  4. Repeat until window closed
  5. Save session to history, show summary chart
"""
import tkinter as tk
from tkinter import font as tkfont
import threading
import time

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
import numpy as np

from ears import speak, take, wishMe
from sensor import (squat, leftbicep, rightbicep, fullbicep,
                    pushup, lunge, abcrunch,
                    jumpingjacks, highknees, mountainclimb)
from memory import save_session, get_history, get_totals, get_streak

# ---------------------------------------------------------------------------
# Palette — warm pilates studio
# ---------------------------------------------------------------------------
PAL = {
    'bg':       '#FAF7F2',   # warm parchment
    'panel':    '#F0EBE1',   # cream card
    'border':   '#E0D5C5',   # soft divider
    'accent':   '#B5956A',   # camel gold
    'accent_l': '#D4BFA0',   # pale camel (hover)
    'dark':     '#3D3228',   # espresso brown
    'mid':      '#7A6550',   # mocha
    'light':    '#A89070',   # pale mocha
    'btn_bg':   '#EEE9DF',   # button face
    'status_bg':'#E8E2D8',   # status pill bg
}

# Warm, muted palette for charts
_COLORS = ['#B5956A','#C4A882','#8FA88A','#7B9EBC','#C48080',
           '#9B8EC4','#C4B080','#B08090','#80A8B0','#A0B880']

# ---------------------------------------------------------------------------
# Workout registry
# ---------------------------------------------------------------------------
WORKOUTS = [
    ("Squats",            "squat"),
    ("Left Bicep Curl",   "leftbicep"),
    ("Right Bicep Curl",  "rightbicep"),
    ("Full Bicep Curl",   "fullbicep"),
    ("Push Ups",          "pushup"),
    ("Lunges",            "lunge"),
    ("Ab Crunches",       "abcrunch"),
    ("Jumping Jacks",     "jumpingjacks"),
    ("High Knees",        "highknees"),
    ("Mountain Climbers", "mountainclimb"),
]

WORKOUT_FN = {
    "squat":        squat,
    "leftbicep":    leftbicep,
    "rightbicep":   rightbicep,
    "fullbicep":    fullbicep,
    "pushup":       pushup,
    "lunge":        lunge,
    "abcrunch":     abcrunch,
    "jumpingjacks": jumpingjacks,
    "highknees":    highknees,
    "mountainclimb":mountainclimb,
}

# ---------------------------------------------------------------------------
# Voice coach query (runs in background during menu)
# ---------------------------------------------------------------------------
_COACH_WORDS = {'coach', 'how', 'what', 'advice', 'suggest', 'tired',
                'hurt', 'pain', 'today', 'week', 'progress'}

def _try_coach(q: str, session: dict):
    """If query looks like a coach question, ask the agent and speak reply."""
    if not any(w in q for w in _COACH_WORDS):
        return False
    try:
        from agent import ask_coach
        history = get_history()
        answer  = ask_coach(q, session, history)
        speak(answer)
        return True
    except Exception as e:
        print(f"[COACH] {e}")
        return False


# ---------------------------------------------------------------------------
# Popup menu
# ---------------------------------------------------------------------------

def show_menu(session: dict):
    """
    Warm beige studio-style tkinter popup.
    Returns (workout_key, target_reps) or (None, None) if closed.
    """
    result = {'workout': None, 'reps': 10}
    root = tk.Tk()
    root.title("Movement Studio")
    root.geometry("520x760")
    root.configure(bg=PAL['bg'])
    root.resizable(False, False)

    f_title   = tkfont.Font(family='Georgia',   size=28, weight='bold')
    f_tagline = tkfont.Font(family='Georgia',   size=11, slant='italic')
    f_btn     = tkfont.Font(family='Helvetica', size=11)
    f_num     = tkfont.Font(family='Georgia',   size=18)
    f_small   = tkfont.Font(family='Helvetica', size=9)
    f_status  = tkfont.Font(family='Helvetica', size=9, slant='italic')
    f_streak  = tkfont.Font(family='Helvetica', size=9, weight='bold')

    # ── Top accent bar ────────────────────────────────────────────────────────
    tk.Frame(root, height=3, bg=PAL['accent']).pack(fill='x')

    # ── Decorative canvas header — dot flanked by ruled lines ─────────────────
    deco = tk.Canvas(root, width=520, height=48, bg=PAL['bg'], highlightthickness=0)
    deco.pack(pady=(16, 0))
    cx = 260
    deco.create_line(cx - 130, 24, cx - 16, 24, fill=PAL['border'], width=1)
    deco.create_oval(cx - 6, 18, cx + 6, 30, fill=PAL['accent'], outline='')
    deco.create_line(cx + 16, 24, cx + 130, 24, fill=PAL['border'], width=1)

    # ── Title + tagline ───────────────────────────────────────────────────────
    tk.Label(root, text="studio", font=f_title,
             fg=PAL['dark'], bg=PAL['bg']).pack(pady=(0, 2))
    tk.Label(root, text="what are we working on today?", font=f_tagline,
             fg=PAL['mid'], bg=PAL['bg']).pack(pady=(0, 12))
    tk.Frame(root, height=1, bg=PAL['border']).pack(fill='x', padx=36)

    # ── Streak badge ──────────────────────────────────────────────────────────
    streak = get_streak()
    if streak > 1:
        sb = tk.Frame(root, bg=PAL['panel'],
                      highlightbackground=PAL['border'], highlightthickness=1)
        sb.pack(pady=(12, 0))
        tk.Label(sb, text=f"  {streak}-day streak  ", font=f_streak,
                 fg=PAL['accent'], bg=PAL['panel'], padx=8, pady=5).pack()

    # ── Reps selector — custom +/− stepper ───────────────────────────────────
    reps_var = tk.IntVar(value=10)
    reps_outer = tk.Frame(root, bg=PAL['bg'])
    reps_outer.pack(pady=(16 if streak <= 1 else 10, 0))
    tk.Label(reps_outer, text="target reps", font=f_small,
             fg=PAL['mid'], bg=PAL['bg']).pack(pady=(0, 6))
    stepper = tk.Frame(reps_outer, bg=PAL['panel'],
                       highlightbackground=PAL['border'], highlightthickness=1)
    stepper.pack()

    def _dec():
        if reps_var.get() > 1:   reps_var.set(reps_var.get() - 1)
    def _inc():
        if reps_var.get() < 200: reps_var.set(reps_var.get() + 1)

    _sbtn = dict(font=f_num, bg=PAL['panel'], fg=PAL['mid'],
                 activebackground=PAL['accent_l'], activeforeground=PAL['dark'],
                 relief='flat', bd=0, padx=18, pady=4, cursor='hand2')
    tk.Button(stepper, text='−', command=_dec, **_sbtn).pack(side='left')
    tk.Frame(stepper, width=1, bg=PAL['border']).pack(side='left', fill='y')
    tk.Label(stepper, textvariable=reps_var, font=f_num,
             fg=PAL['dark'], bg=PAL['panel'], width=3, anchor='center').pack(side='left')
    tk.Frame(stepper, width=1, bg=PAL['border']).pack(side='left', fill='y')
    tk.Button(stepper, text='+', command=_inc, **_sbtn).pack(side='left')

    # ── Status — animated dot + text ─────────────────────────────────────────
    status_var = tk.StringVar(value="listening...")
    status_row = tk.Frame(root, bg=PAL['bg'])
    status_row.pack(pady=(14, 6))
    dot = tk.Canvas(status_row, width=8, height=8, bg=PAL['bg'], highlightthickness=0)
    dot.create_oval(1, 1, 7, 7, fill=PAL['accent'], outline='')
    dot.pack(side='left', padx=(0, 7), pady=1)
    tk.Label(status_row, textvariable=status_var, font=f_status,
             fg=PAL['mid'], bg=PAL['bg']).pack(side='left')

    def select(key):
        result['workout'] = key
        result['reps']    = reps_var.get()
        root.destroy()

    # ── Workout cards — left accent stripe + hover ────────────────────────────
    def _make_card(parent, text, key):
        frame  = tk.Frame(parent, bg=PAL['btn_bg'], cursor='hand2')
        stripe = tk.Frame(frame, width=3, bg=PAL['border'])
        stripe.pack(side='left', fill='y')
        lbl = tk.Label(frame, text=text, font=f_btn, anchor='w',
                       bg=PAL['btn_bg'], fg=PAL['dark'], padx=14, pady=12)
        lbl.pack(side='left', fill='both', expand=True)

        def _on(e):
            frame.configure(bg=PAL['accent_l'])
            stripe.configure(bg=PAL['accent'])
            lbl.configure(bg=PAL['accent_l'])
        def _off(e):
            frame.configure(bg=PAL['btn_bg'])
            stripe.configure(bg=PAL['border'])
            lbl.configure(bg=PAL['btn_bg'])
        def _click(e): select(key)

        for w in (frame, stripe, lbl):
            w.bind('<Enter>',    _on)
            w.bind('<Leave>',    _off)
            w.bind('<Button-1>', _click)
        return frame

    grid = tk.Frame(root, bg=PAL['bg'])
    grid.pack(fill='x', padx=28, pady=(4, 0))
    for i, (name, key) in enumerate(WORKOUTS):
        row, col = divmod(i, 2)
        _make_card(grid, name, key).grid(row=row, column=col,
                                         padx=3, pady=3, sticky='ew')
    grid.columnconfigure(0, weight=1)
    grid.columnconfigure(1, weight=1)

    # ── Footer ────────────────────────────────────────────────────────────────
    tk.Frame(root, height=1, bg=PAL['border']).pack(fill='x', padx=36, pady=(14, 6))
    tk.Label(root, text="say the workout name, or ask your coach anything",
             font=f_small, fg=PAL['light'], bg=PAL['bg']).pack()
    tk.Frame(root, height=2, bg=PAL['accent_l']).pack(fill='x', side='bottom')

    # ── Auto voice listener ───────────────────────────────────────────────────
    def _auto_listen():
        q = take(duration=6)
        if q == "none" or not q.strip():
            root.after(0, status_var.set, "didn't catch that — click a button")
            return

        q_words = q.lower().split()
        for name, key in WORKOUTS:
            name_words = name.lower().split()
            if any(nw.startswith(qw) or qw.startswith(nw)
                   for nw in name_words for qw in q_words if qw):
                root.after(0, status_var.set, f"heard: {name}  —  starting...")
                root.after(400, lambda k=key: select(k))
                return

        root.after(0, status_var.set, f"heard: '{q}'  —  asking coach...")
        threading.Thread(target=_try_coach, args=(q, session), daemon=True).start()
        root.after(0, status_var.set, "not a workout — click a button or speak again")

    threading.Thread(target=_auto_listen, daemon=True).start()

    root.mainloop()
    return result['workout'], result['reps']


# ---------------------------------------------------------------------------
# Summary chart  (warm beige theme)
# ---------------------------------------------------------------------------

def show_summary(session: dict):
    if not session:
        return

    names  = list(session.keys())
    values = list(session.values())
    colors = _COLORS[:len(names)]
    totals = get_totals()

    n     = len(names)
    fig_w = max(5, min(n * 3, 16))
    bar_w = 0.35 if n == 1 else 0.5

    fig, axes = plt.subplots(1, 2 if totals else 1,
                             figsize=(fig_w + (5 if totals else 0), 6))
    fig.patch.set_facecolor(PAL['bg'])

    # --- Today's session bar chart ---
    ax = axes[0] if totals else axes
    ax.set_facecolor(PAL['panel'])
    x    = np.arange(n)
    bars = ax.bar(x, values, color=colors, width=bar_w,
                  edgecolor='#ffffff44', linewidth=0.6, zorder=3)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.02,
                str(val), ha='center', va='bottom',
                color=PAL['dark'], fontsize=13, fontweight='bold',
                fontfamily='Georgia')

    ax.set_xticks(x)
    ax.set_xticklabels(names, color=PAL['mid'], fontsize=10,
                       rotation=15, ha='right')
    ax.tick_params(axis='y', colors=PAL['light'])
    ax.tick_params(axis='x', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.yaxis.grid(True, color=PAL['border'], linestyle='--',
                  linewidth=0.8, zorder=0)
    ax.set_ylim(0, max(values) * 1.25 if values else 10)
    if n == 1:
        ax.set_xlim(-0.5, 0.5)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel('reps', color=PAL['mid'], fontsize=10, fontfamily='Georgia')
    ax.set_title("today's session", color=PAL['accent'], fontsize=14,
                 fontweight='bold', pad=14, fontfamily='Georgia')

    # --- Lifetime totals pie chart ---
    if totals:
        ax2 = axes[1]
        ax2.set_facecolor(PAL['panel'])
        t_names  = list(totals.keys())
        t_values = list(totals.values())
        t_colors = _COLORS[:len(t_names)]
        wedges, texts, autotexts = ax2.pie(
            t_values, labels=t_names, colors=t_colors,
            autopct='%1.0f%%', startangle=140,
            textprops={'color': PAL['dark'], 'fontsize': 9},
        )
        for at in autotexts:
            at.set_fontsize(8)
            at.set_color(PAL['mid'])
        ax2.set_title("lifetime volume", color=PAL['accent'], fontsize=14,
                      fontweight='bold', pad=14, fontfamily='Georgia')

    total  = sum(values)
    streak = get_streak()
    footer = f"today: {total} reps"
    if streak:
        footer += f"   |   {streak}-day streak"
    fig.text(0.98, 0.02, footer, ha='right', va='bottom',
             color=PAL['light'], fontsize=9, fontstyle='italic')

    fig.tight_layout(pad=2)
    filename = f"summary_{time.strftime('%Y%m%d_%H%M%S')}.png"
    fig.savefig(filename, facecolor=PAL['bg'], dpi=150)
    print(f"Chart saved: {filename}")
    plt.show()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    wishMe()

    streak = get_streak()
    if streak > 1:
        speak(f"You're on a {streak}-day streak. Let's keep it going!")

    session = {}

    while True:
        workout_key, target_reps = show_menu(session)
        if workout_key is None:
            break

        fn = WORKOUT_FN.get(workout_key)
        if fn is None:
            continue

        display_name = next(n for n, k in WORKOUTS if k == workout_key)
        speak(f"Let's do {target_reps} {display_name}. Starting in 3 seconds.")
        time.sleep(3)

        reps = fn(target_reps=target_reps)
        session[display_name] = session.get(display_name, 0) + reps

    if session:
        save_session(session)
        speak("Here are your stats for today!")
        for name, reps in session.items():
            speak(f"{name}: {reps} reps")
        show_summary(session)

    speak("Great work today. See you next time!")


if __name__ == '__main__':
    main()
