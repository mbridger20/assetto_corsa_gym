"""Build a concise, editable class presentation and matching PDF/notes from verified project data."""
from __future__ import annotations

import json
import math
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "generated" / "presentation_tools"))
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from acrl_indy.checkpoints import training_signature
from acrl_indy.config import load_config

OUT = REPO / "presentation"
ASSETS = OUT / "assets"
W, H = 1600, 900
SCALE = 120
BG, INK, MUTED = "F4F6FA", "172338", "526176"
BLUE, GREEN, AMBER, WHITE = "2563EB", "15806B", "B96C13", "FFFFFF"
PALE, RULE = "E6EEFF", "D9E0EC"
FONT = Path("C:/Windows/Fonts/arial.ttf")
BOLD = Path("C:/Windows/Fonts/arialbd.ttf")
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W / SCALE), Inches(H / SCALE)
prs.core_properties.title = "Learning to Drive Monza: Reinforcement Learning in Assetto Corsa"
prs.core_properties.subject = "ME597 final presentation: Seb, Shiv, Matt"
prs.core_properties.author = "Seb, Shiv, Matt"
images, guide = [], []


def color(value):
    return RGBColor.from_string(value)


class Slide:
    def __init__(self, number, title, speaker, subtitle="", backup=False):
        self.number, self.title, self.speaker = number, title, speaker
        self.slide = prs.slides.add_slide(prs.slide_layouts[6])
        self.slide.background.fill.solid()
        self.slide.background.fill.fore_color.rgb = color(BG)
        self.im = Image.new("RGB", (W, H), "#" + BG)
        self.draw = ImageDraw.Draw(self.im)
        self.text(70, 35, 1400, 35, "ME597  /  FINAL PROJECT", 23, color=MUTED)
        self.text(70, 102, 1460, 135, title, 57, bold=True)
        if subtitle:
            self.text(72, 250 if "\n" in title else 205, 1450, 66, subtitle, 29, color=MUTED)
        self.line(70, 820, 1530, 820, RULE, 2)
        self.text(70, 842, 1180, 35, f"ASSETTO CORSA RL     /     {speaker}", 22, color=MUTED)
        self.text(1410, 842, 120, 35, "BACKUP" if backup else f"{number:02d} / 09", 22, color=MUTED, align="right")

    def text(self, x, y, w, h, text, size=32, bold=False, color=INK, align="left"):
        font = ImageFont.truetype(str(BOLD if bold else FONT), size)
        lines = text.splitlines() or [""]
        for line in lines:
            if self.draw.textlength(line, font=font) > w + 3:
                raise ValueError(f"Slide {self.number}: text too wide: {line}")
        if len(lines) * size * 1.13 > h + 12:
            raise ValueError(f"Slide {self.number}: text too high: {text}")
        box = self.slide.shapes.add_textbox(Inches(x / SCALE), Inches(y / SCALE), Inches(w / SCALE), Inches(h / SCALE))
        tf = box.text_frame
        tf.clear()
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.word_wrap = False
        for i, line in enumerate(lines):
            paragraph = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            paragraph.text = line
            paragraph.font.name = "Arial"
            paragraph.font.size = Pt(size * 72 / SCALE)
            paragraph.font.bold = bold
            paragraph.font.color.rgb = globals()["color"](color)
            paragraph.line_spacing = 1.13
            paragraph.space_after = Pt(0)
            paragraph.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
            width = self.draw.textlength(line, font=font)
            dx = (w - width) / 2 if align == "center" else w - width if align == "right" else 0
            self.draw.text((x + dx, y + i * size * 1.13), line, font=font, fill="#" + color, anchor="lt")
        return box

    def card(self, x, y, w, h, fill=WHITE):
        shape = self.slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                    Inches(x / SCALE), Inches(y / SCALE), Inches(w / SCALE), Inches(h / SCALE))
        shape.fill.solid()
        shape.fill.fore_color.rgb = color(fill)
        shape.line.fill.background()
        shape.adjustments[0] = .07
        self.draw.rounded_rectangle((x, y, x + w, y + h), radius=18, fill="#" + fill)

    def rect(self, x, y, w, h, fill=BLUE):
        shape = self.slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                    Inches(x / SCALE), Inches(y / SCALE), Inches(w / SCALE), Inches(h / SCALE))
        shape.fill.solid()
        shape.fill.fore_color.rgb = color(fill)
        shape.line.fill.background()
        self.draw.rectangle((x, y, x + w, y + h), fill="#" + fill)

    def line(self, x1, y1, x2, y2, shade=BLUE, width=3):
        from pptx.enum.shapes import MSO_CONNECTOR
        shape = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                    Inches(x1 / SCALE), Inches(y1 / SCALE), Inches(x2 / SCALE), Inches(y2 / SCALE))
        shape.line.color.rgb = color(shade)
        shape.line.width = Pt(width * 72 / SCALE)
        self.draw.line((x1, y1, x2, y2), fill="#" + shade, width=width)

    def image(self, path, x, y, w, h):
        source = Image.open(path).convert("RGB")
        factor = min(w / source.width, h / source.height)
        iw, ih = round(source.width * factor), round(source.height * factor)
        ix, iy = round(x + (w - iw) / 2), round(y + (h - ih) / 2)
        self.slide.shapes.add_picture(str(path), Inches(ix / SCALE), Inches(iy / SCALE),
                                      width=Inches(iw / SCALE), height=Inches(ih / SCALE))
        self.im.paste(source.resize((iw, ih), Image.Resampling.LANCZOS), (ix, iy))

    def finish(self, notes, cues, evidence="", handoff=""):
        full = f"SPEAKER: {self.speaker}\nTARGET: approximately 1 minute\nCUES: {cues}\n\n{notes}"
        if handoff:
            full += "\n\nHANDOFF: " + handoff
        if evidence:
            full += "\n\nEVIDENCE / CAUTION: " + evidence
        self.slide.notes_slide.notes_text_frame.text = full
        guide.append({"number": self.number, "title": self.title, "speaker": self.speaker,
                      "notes": notes, "cues": cues, "evidence": evidence, "handoff": handoff})
        path = ASSETS / f"slide_{self.number:02d}.png"
        self.im.save(path)
        images.append(self.im)


def track_image(path, trace=None):
    pts = pd.read_csv(REPO / "data" / "monza-racing_line.csv")[["pos_x", "pos_y"]].to_numpy()
    im = Image.new("RGB", (1000, 670), "#" + WHITE)
    draw = ImageDraw.Draw(im)
    low, high = pts.min(axis=0), pts.max(axis=0)
    factor = min(890 / (high[0] - low[0]), 540 / (high[1] - low[1]))
    def pixel(a):
        return [(int(55 + (x - low[0]) * factor), int(595 - (y - low[1]) * factor)) for x, y in a]
    poly = pixel(np.vstack([pts, pts[:1]]))
    draw.line(poly, fill="#D3DBE8", width=12, joint="curve")
    draw.line(poly, fill="#" + BLUE, width=4, joint="curve")
    if trace is not None:
        draw.line(pixel(trace[["x", "y"]].to_numpy()), fill="#" + GREEN, width=4, joint="curve")
    im.save(path)


def notes_page(title, blocks):
    im = Image.new("RGB", (1654, 2339), "white")
    draw = ImageDraw.Draw(im)
    x, y = 110, 100
    heading = ImageFont.truetype(str(BOLD), 45)
    body = ImageFont.truetype(str(FONT), 29)
    sub = ImageFont.truetype(str(BOLD), 31)
    for line in textwrap.wrap(title, 52):
        draw.text((x, y), line, font=heading, fill="#" + INK)
        y += 58
    y += 38
    for label, text in blocks:
        draw.text((x, y), label, font=sub, fill="#" + BLUE)
        y += 48
        for para in text.split("\n"):
            for line in textwrap.wrap(para, 92) or [""]:
                if y > 2210:
                    raise ValueError("Speaker guide page overflow")
                draw.text((x, y), line, font=body, fill="#" + INK)
                y += 39
            y += 12
        y += 25
    return im


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    earlier = REPO / "runs/20261202_183553_733710_sac"
    recent = REPO / "runs/20261206_235115_919263_sac"
    assert training_signature(load_config(earlier / "config.yml")) == training_signature(load_config(recent / "config.yml"))
    windows = [pd.read_csv(p / "summary.csv").tail(100) for p in (earlier, recent)]
    values = [{"laps": int(w.lap_completed.sum()), "clean": int(w.success.sum()),
               "rms": float(np.sqrt((w.lat_rms**2 * w.ep_steps).sum() / w.ep_steps.sum())),
               "distance_m": float(w.progress_m.mean()), "end_steps": int(w.step.iloc[-1])} for w in windows]
    eval_path = REPO / "runs/20261205_000431_237165_sac/model/best_reward/eval"
    flying_ready = False
    flying_files = [eval_path.with_name(folder) / "metrics.json"
                    for folder in ("eval_flying", "eval_flying_track_limits")]
    for result in sorted((p for p in flying_files if p.exists()), key=lambda p: p.stat().st_mtime, reverse=True):
        candidate = json.loads(result.read_text())
        if (candidate.get("timing_mode") == "flying" and candidate.get("lap_completed") == 1
                and candidate.get("lap_time_s") is not None and candidate.get("lap_valid", False)
                and candidate.get("oot_events", 0) == 0):
            flying_ready = True
            eval_path = result.parent
            break
    evaluation = json.loads((eval_path / "metrics.json").read_text())
    trace = pd.read_csv(eval_path / "trace.csv")
    assert evaluation["lap_completed"] == 1
    track_image(ASSETS / "monza.png")
    track_image(ASSETS / "evaluated_path.png", trace)

    s = Slide(1, "Can an agent learn\nto drive Monza?", "Seb", "Reinforcement learning in Assetto Corsa")
    s.card(70, 310, 570, 400)
    s.text(105, 347, 510, 60, "BMW Z4 GT3", 46, True)
    s.text(105, 435, 510, 145, "Complete the lap.\nFollow the racing line.\nKeep control.", 34)
    s.text(105, 635, 510, 45, "Seb  /  Shiv  /  Matt", 28, color=MUTED)
    s.image(ASSETS / "monza.png", 695, 300, 810, 460)
    s.finish("Imagine reaching a chicane at racing speed. The driver must brake, steer and accelerate in the right sequence. Our question was whether an agent could learn that coordination through experience. We used Assetto Corsa as a simulator, with the BMW Z4 GT3 on Monza. The goal was to complete a lap while tracking a supplied racing line and staying under control. This is a simulation project, so we are demonstrating learned driving in this environment, not claiming the policy can drive a real car. Seb will cover the problem and setup, Shiv the learning method, and Matt the experiments and results.",
             "Chicane / coordination / simulator", "Car, track and reference are recorded in configs/monza.yml.")

    s = Slide(2, "Why use machine learning?", "Seb", "Learn coordinated control from experience")
    for x, title, body in [(70, "Coupled decisions", "Steering, braking\nand throttle interact."),
                            (570, "Changing conditions", "The same action behaves\ndifferently at speed."),
                            (1070, "Learned policy", "Improve decisions\nthrough trial and feedback.")]:
        s.card(x, 325, 460, 255)
        s.text(x + 30, 363, 405, 70, title, 33, True)
        s.text(x + 30, 448, 405, 95, body, 29)
    s.text(75, 645, 1440, 90, "Our non-ML baseline proved the controls worked.\nRL learned coordinated control from experience.", 31, color=BLUE)
    s.finish("Machine learning is useful because driving is a sequence of coupled decisions. A steering input that is safe at one speed may fail at another, and braking changes the conditions for the next turn. Reinforcement learning lets a policy adjust those decisions through feedback. We also built a classical pure-pursuit and speed-control baseline. It completed a careful lap, which showed that the simulator interface and steering direction worked. So ML was not necessary simply to move around the track. We used it to investigate learning a coordinated driving policy. The baseline and later racing-line policy had different objectives and speeds, so we do not treat them as a controlled speed comparison.",
             "Coupled controls / baseline / learned behavior", "Live baseline: 57.7 km/h mean, centerline RMS 0.253 m, no off-track events; docs/RESULTS.md. Baseline follows centerline; later RL follows racing line.")

    s = Slide(3, "Where the system and data came from", "Seb", "Existing foundation, project-specific integration")
    for x, title, body in [(70, "Assetto Corsa", "Simulation + telemetry"),
                            (570, "Gym interface", "Sensors + virtual controls"),
                            (1070, "Our RL pipeline", "Rewards + training + analysis")]:
        s.card(x, 330, 460, 200)
        s.text(x + 25, 367, 410, 55, title, 35, True)
        s.text(x + 25, 445, 410, 60, body, 26)
    s.text(530, 398, 38, 65, "→", 40, color=BLUE)
    s.text(1030, 398, 38, 65, "→", 40, color=BLUE)
    s.text(95, 610, 1370, 65, "125 observation values     •     3 controls     •     25 updates/second", 34, True, color=BLUE)
    s.text(95, 710, 1370, 50, "Training data: simulator interactions, not human-labeled driving examples.", 28, color=MUTED)
    s.finish("We began with the open-source assetto_corsa_gym environment and the working test_client and test_gym notebooks. The simulator supplies telemetry; the plugin and virtual controller let Python observe the car and issue commands. Our policy receives 125 observation values and outputs steering, throttle and brake at 25 updates per second. These observations include vehicle state, track information and history. Training examples are generated by the car's own interactions with the simulator. We did not collect a supervised dataset of correct human actions. The racing reference is supplied with the track assets. Our project adapted that foundation with validation, reference-aware rewards, steering controls, saving and analysis.",
             "Upstream credit / self-generated data / 25 Hz",
             "Upstream: https://github.com/dasGringuen/assetto_corsa_gym . Project: https://github.com/shivpatel6246/asseto_corsa_RL . Existing SAC is reused; it was not invented for this project.",
             "Now that the simulator can exchange data and controls, Shiv will explain how the policy learns.")

    s = Slide(4, "Reinforcement learning: learn by acting", "Shiv", "Feedback rewards useful driving decisions")
    entries = [(70, "Observe", "Speed + track + history"), (450, "Act", "Steer + throttle + brake"),
               (830, "Receive feedback", "Progress − penalties"), (1210, "Learn", "Update the policy")]
    for x, title, body in entries:
        s.card(x, 350, 320, 225, PALE if x == 1210 else WHITE)
        s.text(x + 20, 390, 280, 65, title, 30, True)
        # Keep each explanation short enough to read at presentation distance.
        lines = {"Observe": "Vehicle + track\ninformation", "Act": "Three continuous\ncontrol outputs",
                 "Receive feedback": "Progress minus\ndriving penalties", "Learn": "Improve future\ndecisions"}[title]
        s.text(x + 20, 473, 280, 80, lines, 27)
    for x in (397, 777, 1157):
        s.text(x, 425, 46, 65, "→", 42, color=BLUE)
    s.text(100, 655, 1400, 65, "The policy learns useful behavior over a sequence of decisions.", 33, color=BLUE)
    s.finish("This is reinforcement learning, a form of machine learning in which an agent acts and receives feedback. The observation describes the current driving situation. The policy chooses continuous steering, throttle and brake commands, then the simulator returns a new observation and a reward. Repeated experience updates the policy. We do not tell the network the correct action at every instant. Instead, the reward encourages forward progress, tracking accuracy and smoother control. A corner illustrates why decisions matter over time: braking can reduce immediate speed while making a later turn possible. The policy is learning a sequence of decisions, rather than classifying an image or fitting human-labeled steering examples.",
             "Observe / act / feedback", "Learning loop verified in src/acrl_indy/train.py and upstream Agent.")

    s = Slide(5, "Why Soft Actor-Critic?", "Shiv", "SAC is built for continuous actions and reusable experience")
    s.card(70, 330, 450, 300)
    s.text(105, 370, 375, 60, "Actor", 43, True, color=BLUE)
    s.text(105, 465, 375, 110, "Chooses steering,\nthrottle and brake.", 32)
    s.card(575, 330, 450, 300)
    s.text(610, 370, 375, 60, "Two critics", 43, True, color=BLUE)
    s.text(610, 465, 375, 110, "Estimate the future\nvalue of an action.", 32)
    s.card(1080, 330, 450, 300)
    s.text(1115, 370, 375, 60, "Replay memory", 38, True, color=BLUE)
    s.text(1115, 465, 375, 110, "Reuse previous\ndriving experience.", 32)
    s.text(95, 705, 1400, 50, "Explore during training  →  use deterministic actions for evaluation", 30, color=MUTED)
    s.finish("Our model uses Soft Actor-Critic, or SAC, an existing off-policy actor-critic reinforcement-learning method. The actor is the neural network that chooses the three controls. Two critics estimate the future reward of those choices. Replay memory stores experiences so they can be reused for learning, which is valuable because this simulator runs in real time. Our implementation uses a stochastic actor during training, balancing reward with exploration. During evaluation, it uses deterministic actions to examine the behavior the policy has learned. We integrated the upstream SAC implementation rather than designing a new algorithm. The project work focuses on the driving task, reliable interaction, rewards, control behavior and evaluation.",
             "Actor / two critics / reuse experience", "SAC: Haarnoja, Zhou, Abbeel and Levine, 2018, https://arxiv.org/abs/1801.01290 . Actual implementation: upstream algorithm/discor/discor/algorithm/sac.py.")

    s = Slide(6, "Reward the driving behavior we want", "Shiv", "We moved from the centerline to the supplied racing line")
    for x, sign, title, body, shade in [(70, "+", "Forward progress", "Move along the racing line.", GREEN),
                                        (570, "−", "Tracking error", "Penalize lateral deviation.", BLUE),
                                        (1070, "−", "Abrupt steering", "Penalize rapid changes.", AMBER)]:
        s.card(x, 315, 460, 280)
        s.text(x + 30, 340, 100, 90, sign, 65, True, shade)
        s.text(x + 30, 448, 405, 55, title, 34, True)
        s.text(x + 30, 530, 410, 45, body, 27)
    s.text(95, 655, 1400, 65, "80 ms steering filter  •  tighter steering-rate limits at high speed", 32, color=BLUE)
    s.text(95, 735, 1400, 40, "Saved actor transferred; new task collected fresh replay.", 27, color=MUTED)
    s.finish("The reward adds progress along the selected line and subtracts lateral-error and steering penalties. We initially used a geometric centerline, then switched the task to the supplied racing reference. Both the reward and the policy's track observations use that selected line. We also observed steering chatter, so we introduced an 80-millisecond steering filter, a small deadband and a speed-dependent steering-rate limit. Rate and rate-change penalties make abrupt movement costly. We retained learned policy weights when changing the task but collected fresh replay because old rewards and control mappings were no longer compatible. These changes were combined with more training, so we cannot isolate how much improvement came from any single change.",
             "Progress / racing line / smooth control", "Monza defaults: low-speed wheel-rate limit 450 deg/s, taper to 180 deg/s by 120 km/h; reward and steering.py. These settings are initial choices, not proven optimal.",
             "Matt will now show what the training logs and the saved-policy evaluation actually demonstrate.")

    s = Slide(7, "More laps, with closer tracking", "Matt", "Equal 100-episode windows: December 2 vs December 7")
    for x, label, key in [(70, "Completed laps / 100", "laps"), (575, "Clean laps / 100", "clean")]:
        s.card(x, 300, 450, 395)
        s.text(x + 25, 325, 405, 60, label, 31, True)
        for bx, entry, fill, tag in [(x + 90, values[0], "AAB7CE", "Dec 2"), (x + 260, values[1], BLUE, "Dec 7")]:
            value = entry[key]
            height = value * 4.7
            s.rect(bx, 625 - height, 95, height, fill)
            s.text(bx - 10, 570 - height, 115, 55, str(value), 42, True, fill, "center")
            s.text(bx - 15, 642, 130, 40, tag, 26, color=MUTED, align="center")
    s.card(1080, 300, 450, 395)
    s.text(1110, 325, 390, 80, "Racing-line RMS", 32, True)
    s.text(1110, 445, 390, 85, f"{values[0]['rms']:.2f} m", 62, True, MUTED)
    s.text(1110, 555, 390, 85, f"→ {values[1]['rms']:.2f} m", 62, True, BLUE)
    s.text(80, 727, 1450, 45, "Clean: RMS < 1 m, maximum error < 3 m, zero off-track events.", 27, color=INK)
    s.text(80, 775, 1450, 35, "Training windows use exploration and varied reset positions.", 23, color=MUTED)
    s.finish(f"We compared the last 100 completed episodes from two saved sessions, using the same task settings. Completed laps increased from {values[0]['laps']} to {values[1]['laps']} out of 100. Laps satisfying all our tracking criteria increased from {values[0]['clean']} to {values[1]['clean']}. The criteria are RMS lateral error below one meter, maximum error below three meters and no off-track events. The step-weighted RMS error also decreased from {values[0]['rms']:.2f} to {values[1]['rms']:.2f} meters. This is evidence of useful learning, but not universal reliability: most attempts in the latest window still did not satisfy every criterion. These are exploratory training episodes with varying reset locations, not a controlled held-out comparison of two fixed policies.",
             "Equal windows / completion / limits", f"Sources: {earlier.relative_to(REPO)}/summary.csv and {recent.relative_to(REPO)}/summary.csv, last 100 completed episodes each. End steps: {values[0]['end_steps']:,} and {values[1]['end_steps']:,}. RMS is weighted by episode step count. A clean lap means the code's success flag.")

    elapsed = evaluation["lap_time_s"] if flying_ready else None
    timed = f"{int(elapsed // 60)}:{elapsed % 60:05.2f}" if flying_ready else "Pending"
    title = "A lap timed from start to finish" if flying_ready else "Start/finish timing needs a fresh run"
    subtitle = ("One deterministic attempt; untimed approach excluded" if flying_ready else
                "Historical tracking evidence shown; new flying-lap time pending")
    s = Slide(8, title, "Matt", subtitle)
    s.card(70, 305, 615, 405)
    s.text(105, 340, 545, 110, timed, 100, True, BLUE)
    s.text(105, 475, 545, 100, "First crossing starts timing.\nNext crossing ends the lap.", 32)
    metric_label = "Measured" if flying_ready else "Historical"
    s.text(105, 605, 545, 95, f"{metric_label} RMS {evaluation['lat_rms']:.2f} m\nMax {evaluation['lat_max']:.2f} m / {evaluation['oot_events']} off-track events", 30, True, GREEN)
    s.image(ASSETS / "evaluated_path.png", 730, 305, 800, 405)
    footer = (f"Tracking checks: {'PASS' if evaluation['success'] else 'NOT MET'}; one attempt, repeated trials still needed."
              if flying_ready else "The earlier 1:59.81 measured distance from reset and is not a flying-lap result.")
    s.text(85, 742, 1440, 40, footer, 25, color=MUTED)
    if flying_ready:
        speech = (f"The evaluator drives an untimed approach to start/finish. The first forward crossing starts timing, and the next crossing after a full lap stops it. This deterministic attempt recorded {elapsed:.2f} seconds, or {timed}, with RMS tracking error {evaluation['lat_rms']:.2f} meters and maximum error {evaluation['lat_max']:.2f} meters. Approach samples are excluded. Timing uses a freshly reported AC lap time when available, otherwise interpolation between telemetry samples. The evaluation goal was {evaluation.get('evaluation_goal', 'tracking_accuracy')}. Valid lap completion and tight line tracking are separate goals: the tracking check {'passed' if evaluation['success'] else 'was not met'}. This is one completed attempt, not a reliability estimate; repeated standardized trials remain necessary.")
    else:
        speech = (f"The evaluator now drives an untimed approach to start/finish. The first forward crossing starts timing, and the next crossing after a full lap stops it. A fresh run is needed before we can report that flying-lap time. The earlier 1 minute 59.81 seconds measured a lap's distance from the reset position, so it cannot be relabeled as a flying lap. We retain its historical tracking evidence: RMS error {evaluation['lat_rms']:.2f} meters, maximum error {evaluation['lat_max']:.2f} meters, and no off-track events. The green path belongs to that historical rollout. After the new evaluation finishes, the presentation builder will use its start/finish result. Repeated trials remain necessary to assess reliability.")
    s.finish(speech, "Untimed approach / two crossings / measured evidence",
             f"Exact source: {eval_path.relative_to(REPO)}/metrics.json and trace.csv. Flying-lap result available: {flying_ready}. This checkpoint differs from the latest training window shown on slide 7.")

    s = Slide(9, "Team roles and the next experiment", "Matt", "Proposed contribution descriptions—confirm with the team")
    for x, name, title, body in [(70, "Seb", "Setup + validation", "Simulation interface\nSmoke tests + baseline"),
                                (570, "Shiv", "Learning + controls", "SAC + reward design\nRacing line + steering"),
                                (1070, "Matt", "Experiments + evidence", "Training + TensorBoard\nMetrics + evaluation")]:
        s.card(x, 315, 460, 285)
        s.text(x + 30, 345, 405, 65, name, 49, True, BLUE)
        s.text(x + 30, 440, 405, 55, title, 30, True)
        s.text(x + 30, 520, 405, 75, body, 28)
    s.text(95, 660, 1420, 90, "Next: repeatable evaluations, targeted corner tuning,\nand tests on additional tracks.", 34, color=BLUE)
    s.finish("The project produced a working simulation-to-policy pipeline, a configurable racing-line reward, smoother control, resumable training and measurable evaluation outputs. The suggested contribution split is Seb on setup and validation, Shiv on learning and controls, and Matt on experiments and evidence; confirm these descriptions with the team before presenting. The result is a policy that can complete accurate laps, with continuing failures concentrated at difficult corners. Our next experiment would compare checkpoints under consistent starting conditions, then change one braking, reward or steering setting at a time. More tracks and cars would test generalization, which we have not yet demonstrated. The main lesson is that reliable interaction, reward design and evaluation matter alongside the learning algorithm.",
             "Contribution split / remaining corners / next test", "Contribution assignments were proposed for presentation planning, not established from authorship records. Generalization and repeated deterministic success remain unverified.",
             "Thank you. Seb can take setup questions, Shiv learning/control questions, and Matt results/evaluation questions.")

    s = Slide(10, "Sources and evidence", "Reference backup", "Not part of the nine-minute speaking plan", backup=True)
    sources = [
        ("Algorithm", "Haarnoja et al. (2018), Soft Actor-Critic", "https://arxiv.org/abs/1801.01290"),
        ("Environment", "dasGringuen / assetto_corsa_gym", "https://github.com/dasGringuen/assetto_corsa_gym"),
        ("Project", "shivpatel6246 / asseto_corsa_RL", "https://github.com/shivpatel6246/asseto_corsa_RL"),
        ("Results", "Local training CSVs + deterministic evaluation JSON", "Dec 2 / Dec 7 training windows; Dec 5 saved-policy evaluation"),
    ]
    for i, (label, title, url) in enumerate(sources):
        y = 290 + i * 122
        s.text(80, y, 230, 45, label, 29, True, BLUE)
        s.text(330, y, 1200, 45, title, 29, True)
        box = s.text(330, y + 45, 1200, 45, url, 25, color=MUTED)
        if url.startswith("https://"):
            for run in box.text_frame.paragraphs[0].runs:
                run.hyperlink.address = url
    s.finish("Reference backup only. Credit the environment, track assets and upstream SAC implementation. The team's project adapted these components; it did not invent SAC or the simulator. Performance claims come from the identified local artifacts, not from the cited algorithm paper. The supplied ME597 rubric awards 6 points for delivery, 6 for content/organization and 3 for enthusiasm/audience awareness.",
             "Credit foundations / identify evidence", "Rubric source: Final Presentation Evaluation Rubric-F2026.pdf, supplied by the user. No source code is included in the deck.")

    prs.save(OUT / "Assetto_Corsa_RL_Final_Presentation.pptx")
    images[0].save(OUT / "Assetto_Corsa_RL_Final_Presentation.pdf", "PDF", save_all=True,
                   append_images=images[1:], resolution=150, quality=95)

    notes = [notes_page("Presentation speaking guide", [
        ("Format", "Nine main slides, approximately one minute each. Slide 10 is a reference backup. Seb presents slides 1-3; Shiv presents slides 4-6; Matt presents slides 7-9. Each speaker has approximately three minutes."),
        ("Proposed contribution descriptions", "Seb: configure the simulator/plugin/controller setup; validate telemetry, controls and resets; prepare/check track assets and the classical baseline.\nShiv: integrate SAC; configure observations/actions, the reward and racing-line target; implement steering filtering and checkpoint/warm-start behavior.\nMatt: run training experiments; monitor TensorBoard and compare episode windows; diagnose repeated failures and document deterministic evaluation and limitations.\nThese are suggested role assignments supplied for planning, not verified historical authorship. Adjust them to match actual contributions."),
        ("Delivery", "Use each slide's three cue words rather than reading the paragraph. Rehearse to about 55-65 seconds per slide. Make eye contact, vary emphasis and pause after a result. Practice the two named handoffs."),
    ])]
    for item in guide[:9]:
        blocks = [("Speaker and timing", f"{item['speaker']} - approximately one minute. Cue words: {item['cues']}"),
                  ("Suggested speaking notes", item["notes"])]
        if item["handoff"]:
            blocks.append(("Transition", item["handoff"]))
        blocks.append(("Evidence and boundaries", item["evidence"]))
        notes.append(notes_page(f"Slide {item['number']}: {item['title'].replace(chr(10), ' ')}", blocks))
    notes.append(notes_page("How this presentation meets the rubric", [
        ("Delivery: 6 of 15 points", "All three members speak for approximately three minutes. Sparse slides and cue words support eye contact. Practice changes in emphasis and the Seb-to-Shiv and Shiv-to-Matt handoffs. Use the notes as rehearsal support rather than reading them word-for-word."),
        ("Content and organization: 6 of 15 points", "Slides 1-3 establish the problem, why ML is appropriate, and the origin of the system and training data. Slides 4-6 explain the learning type, SAC and the reward/control design. Slides 7-8 present measured training and evaluation evidence with limitations. Slide 9 concludes with roles and feasible next steps. The backup slide credits external work."),
        ("Audience awareness: 3 of 15 points", "Open with the familiar challenge of entering a chicane. Define actor, critic and replay in plain language. Explain why completion and tracking matter more than reward alone. Close with what the evidence demonstrates and the unanswered question of repeatability."),
        ("Claims to keep precise", "The data are simulator interactions, not labeled expert demonstrations. Training windows involve exploration and different reset locations. A single deterministic attempt is not a reliability estimate. The historical 1:59.81 figure is elapsed lap-distance rollout time from reset and cannot be relabeled as a flying lap. A new time is shown only after eval_flying records a completed crossing-to-crossing lap. No real-world driving or cross-track generalization is demonstrated."),
    ]))
    notes[0].save(OUT / "Speaker_Guide_Seb_Shiv_Matt.pdf", "PDF", save_all=True,
                  append_images=notes[1:], resolution=150, quality=95)
    (OUT / "presentation_content.json").write_text(json.dumps({"slides": guide, "training_windows": values,
                 "evaluation": evaluation, "flying_lap_ready": flying_ready,
                 "rubric": {"delivery": 6, "content_organization": 6, "audience_awareness": 3}}, indent=2), encoding="utf-8")
    script_lines = ["PRESENTATION GUIDE: SEB, SHIV, MATT", "Nine main slides, approximately one minute each.",
                    "Proposed contribution assignments; verify against actual work."]
    for item in guide[:9]:
        script_lines.extend([f"SLIDE {item['number']}: {item['title'].replace(chr(10), ' ')}",
                             "Speaker: " + item["speaker"], "Cue words: " + item["cues"], item["notes"],
                             "Transition: " + item["handoff"], "Evidence: " + item["evidence"]])
    (OUT / "Speaker_Guide_Seb_Shiv_Matt.txt").write_text("\n\n".join(script_lines), encoding="utf-8")
    # A compact overview lets the complete deck be visually checked before delivery.
    thumbs = Image.new("RGB", (1600, 3 * 335), "#E4E8EF")
    for i, im in enumerate(images[:9]):
        im = im.resize((510, 287), Image.Resampling.LANCZOS)
        thumbs.paste(im, (15 + (i % 3) * 530, 15 + (i // 3) * 335))
    thumbs.save(OUT / "slide_overview.png")
    print("Created 9 main slides + 1 sources backup")
    print("Speaking split: Seb 1-3; Shiv 4-6; Matt 7-9")
    print(json.dumps({"training_windows": values, "evaluation_time_s": elapsed}, indent=2))
    for p in OUT.glob("*.p*"):
        print(p, p.stat().st_size)


if __name__ == "__main__":
    main()
