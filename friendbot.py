#!/usr/bin/env python3
"""
friendbot: chat with a local AI imitation of how a friend texts.

Runs on this computer. It talks to Ollama on 127.0.0.1 and to nothing else,
with one exception: the button "Get titles and covers online" sends your saved
TikTok links to tiktok.com. Screenshots are read in memory and never saved.
Messages, links and the chat are kept in the folder "friendbot_data" next to
this file until you press "Delete everything".

Needs: Python 3.9 or newer (no extra packages) and Ollama with one vision model:

    ollama pull qwen3-vl:4b-instruct      (3.3 GB)
    ollama pull qwen3-vl:8b-instruct      (6.2 GB, for stronger computers)

Start:   python3 friendbot.py      (Mac, Linux)
         python friendbot.py       (Windows)
Moving to another computer: copy this file and the folder "friendbot_data".
Options: --data FOLDER   keep another friend in a separate folder
         --phone         also open it to your phone on the same Wi-Fi, with a secret link
         --port N        use another port for the page (default 8765)
         --ollama-port N if Ollama does not run on 11434
         --no-browser    do not open the page automatically
"""

import argparse
import hmac
import json
import math
import os
import random
import re
import secrets
import shutil
import socket
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

NUM_CTX = 8192            # the same for every call, so Ollama never reloads the model
CORE_EXAMPLES = 10        # fixed example replies (cached by Ollama between messages)
CLOSE_EXAMPLES = 6        # example replies picked to match the current message
HISTORY_TURNS = 24        # how much of the running chat the model sees
SHOWN = 300               # newest messages of a long import shown for checking
PULSE = 8                 # seconds between signs of life while the model works
MAX_BODY = 40 * 1024 * 1024

# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------

EMOJI = re.compile(
    "(?:[\U0001F1E6-\U0001F1FF]{2}"
    "|[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\u2B55\u2764\u203C\u2049]"
    "(?:\uFE0F|[\U0001F3FB-\U0001F3FF])?"
    "(?:\u200D[\U0001F300-\U0001FAFF\u2600-\u27BF]\uFE0F?)*)"
)
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?", re.UNICODE)


@lru_cache(maxsize=50000)
def norm(text):
    """Letters and digits only, for comparing two readings of one message."""
    slim = re.sub(r"[\W_]+", "", text.casefold(), flags=re.UNICODE)
    return slim or re.sub(r"\s+", "", text)


def one_line(text):
    return re.sub(r"\s+", " ", text).strip()


def natural_key(name):
    return [int(p) if p.isdigit() else p.casefold() for p in re.split(r"(\d+)", name)]


# --------------------------------------------------------------------------
# Joining screenshots: neighbours usually overlap by a few messages
# --------------------------------------------------------------------------

def is_video(m):
    return m.get("kind") == "video"


def video_note(about):
    return "[sends you a TikTok: %s]" % about if about else "[sends you a TikTok, no description]"


def same_message(a, b):
    if a["side"] != b["side"] or is_video(a) != is_video(b):
        return False
    x, y = norm(a["text"]), norm(b["text"])
    if x == y:
        return True
    if min(len(x), len(y)) < 6 or abs(len(x) - len(y)) > 0.2 * max(len(x), len(y)):
        return False
    m = SequenceMatcher(None, x, y, autojunk=False)
    return m.quick_ratio() >= 0.88 and m.ratio() >= 0.88


def both_videos(a, b):
    """The model words the same preview picture differently each time it sees it."""
    return a["side"] == b["side"] and is_video(a) and is_video(b)


def overlap(a, b):
    """How many messages at the end of a are repeated at the start of b."""
    for k in range(min(len(a), len(b)), 0, -1):
        tail, head = a[-k:], b[:k]
        exact = 0
        for i, (x, y) in enumerate(zip(tail, head)):
            if same_message(x, y):
                exact += 1
                continue
            if both_videos(x, y):
                continue
            # A bubble can be cut off by the edge of the screenshot.
            nx, ny = norm(x["text"]), norm(y["text"])
            cut_top = i == 0 and len(ny) >= 6 and nx.endswith(ny)
            cut_bottom = i == k - 1 and len(nx) >= 6 and ny.startswith(nx)
            if x["side"] == y["side"] and not is_video(x) and not is_video(y) and (cut_top or cut_bottom):
                continue
            break
        else:
            if exact >= 2 or (exact and len(norm(head[-1]["text"])) >= 12):
                return k
    return 0


def join(a, b, k):
    middle = [x if len(x["text"]) >= len(y["text"]) else y for x, y in zip(a[-k:], b[:k])]
    return a[:-k] + middle + b[k:]


def contains(big, small):
    if len(small) < 2 or len(small) > len(big):
        return False
    return any(all(same_message(x, y) or both_videos(x, y) for x, y in zip(big[i:], small))
               for i in range(len(big) - len(small) + 1))


def merge_shots(shots):
    """Turn single screenshots into continuous stretches of conversation."""
    segments = []
    for shot in sorted(shots, key=lambda s: natural_key(s["name"])):
        new = [dict(m) for m in shot["messages"] if m["text"].strip() or is_video(m)]
        if new:
            segments.append(new)
    changed = True
    while changed:
        changed = False
        for i in range(len(segments)):
            for j in range(i + 1, len(segments)):
                a, b = segments[i], segments[j]
                if contains(a, b):
                    merged = a
                elif contains(b, a):
                    merged = b
                else:
                    k = overlap(a, b)
                    if k:
                        merged = join(a, b, k)
                    else:
                        k = overlap(b, a)      # screenshots taken while scrolling up
                        if not k:
                            continue
                        merged = join(b, a, k)
                segments[i] = merged
                del segments[j]
                changed = True
                break
            if changed:
                break
    return segments


def split_by_time(messages, gap=6 * 3600):
    """An export has times: a long pause starts a new conversation."""
    out = []
    for m in messages:
        if not out or (m.get("at") and out[-1][-1].get("at") and m["at"] - out[-1][-1]["at"] > gap):
            out.append([])
        out[-1].append(m)
    return out


def to_turns(segment):
    turns = []
    for m in segment:
        if not turns or turns[-1]["side"] != m["side"]:
            turns.append({"side": m["side"], "lines": [], "videos": []})
        turns[-1]["videos" if is_video(m) else "lines"].append(one_line(m["text"]))
    return turns


def reply_pairs(segments):
    """Every place where the friend answered you: what you wrote, what they wrote."""
    pairs = []
    for segment in segments:
        turns = to_turns(segment)
        for a, b in zip(turns, turns[1:]):
            if a["side"] == "me" and b["side"] == "friend" and b["lines"]:
                pairs.append({"me": "\n".join(a["lines"] + [video_note(v) for v in a["videos"]]), "friend": b["lines"]})
    return pairs


# --------------------------------------------------------------------------
# Measuring how the friend writes
# --------------------------------------------------------------------------

def share(items, test):
    return sum(1 for i in items if test(i)) / len(items) if items else 0.0


def starts_lower(t):
    m = re.search(r"[^\W\d_]", t)
    return bool(m) and m.group().islower()


def typical_words(mine, theirs, limit=12):
    """Words and word pairs the friend uses clearly more than you do."""
    def grams(messages):
        c = Counter()
        for t in messages:
            w = [x.casefold() for x in WORD.findall(t)]
            c.update(set(w))
            c.update({" ".join(p) for p in zip(w, w[1:])})
        return c
    f, m = grams(theirs), grams(mine)
    nf, nm = max(len(theirs), 1), max(len(mine), 1)
    scored = []
    for g, n in f.items():
        if n < 3 or len(g) < 2:
            continue
        ratio = ((n + 0.5) / nf) / ((m[g] + 0.5) / nm)
        if ratio >= 2:
            scored.append((math.log(ratio) * n, g))
    out = []
    for _, g in sorted(scored, reverse=True):
        if not any(g in o or o in g for o in out):
            out.append(g)
        if len(out) == limit:
            break
    return out


def measure(segments):
    theirs = [m["text"] for s in segments for m in s if m["side"] == "friend" and not is_video(m)]
    mine = [m["text"] for s in segments for m in s if m["side"] == "me" and not is_video(m)]
    if not theirs:
        return None
    turns = [len(t["lines"]) for s in segments for t in to_turns(s)
             if t["side"] == "friend" and t["lines"]]
    words = sorted(len(t.split()) for t in theirs)
    lettered = [t for t in theirs if re.search(r"[^\W\d_]", t)]
    texty = [t for t in lettered if len(t.split()) > 1] or lettered
    emojis = Counter(e for t in theirs for e in EMOJI.findall(t))
    ordered = sorted(turns)
    return {
        "count": len(theirs),
        "mine": len(mine),
        "words": statistics.median(words),
        "words_long": words[min(len(words) - 1, int(len(words) * 0.9))],
        "bubbles": statistics.median(turns),
        "bubbles_long": ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))],
        "lower_start": share(lettered, starts_lower),
        "all_lower": share(lettered, lambda t: t == t.lower()),
        "period": share(texty, lambda t: bool(re.search(r"(?<!\.)\.$", t.strip()))),
        "question": share(theirs, lambda t: "?" in t),
        "exclaim": share(theirs, lambda t: "!" in t),
        "emoji_share": share(theirs, lambda t: bool(EMOJI.search(t))),
        "emojis": [e for e, _ in emojis.most_common(6)],
        "stretched": share(theirs, lambda t: bool(re.search(r"([^\W\d_])\1\1", t))),
        "sayings": typical_words(mine, theirs),
    }


def pct(x):
    return "%d%%" % round(x * 100)


def describe(stats):
    """The measurements as plain sentences, for the page and for the model."""
    if not stats:
        return []
    out = ["Usually %g words per message, rarely more than %d." % (stats["words"], stats["words_long"])]
    if stats["bubbles_long"] > stats["bubbles"]:
        out.append("Usually sends %g in a row, sometimes %d." % (stats["bubbles"], stats["bubbles_long"]))
    elif stats["bubbles"] > 1:
        out.append("Usually sends %g messages in a row." % stats["bubbles"])
    else:
        out.append("Sends one message at a time.")
    if stats["all_lower"] >= 0.7:
        out.append("Writes %s of messages entirely in lowercase." % pct(stats["all_lower"]))
    else:
        out.append("Starts %s of messages with a lowercase letter." % pct(stats["lower_start"]))
    out.append("Ends %s of longer messages with a full stop." % pct(stats["period"]))
    if stats["emojis"]:
        out.append("Uses emojis in %s of messages, mostly %s." % (pct(stats["emoji_share"]), " ".join(stats["emojis"])))
    else:
        out.append("Uses no emojis.")
    if stats["stretched"] >= 0.05:
        out.append("Stretches words (like heyyy) in %s of messages." % pct(stats["stretched"]))
    if stats["sayings"]:
        out.append("Says these more than you do: %s." % ", ".join(stats["sayings"]))
    return out


# --------------------------------------------------------------------------
# Finding past replies that fit the current message
# --------------------------------------------------------------------------

def features(text):
    t = " " + re.sub(r"\s+", " ", text.casefold()).strip() + " "
    c = Counter("w:" + w for w in WORD.findall(t))
    c.update(t[i:i + 3] for i in range(len(t) - 2))
    return c


class Finder:
    def __init__(self, pairs):
        self.pairs = pairs
        raw = [features(p["me"]) for p in pairs]
        df = Counter(k for f in raw for k in f)
        n = len(raw)
        self.idf = {k: math.log((n + 1) / (v + 0.5)) for k, v in df.items()}
        self.vectors = [self.weigh(f) for f in raw]

    def weigh(self, f):
        v = {k: (1 + math.log(c)) * self.idf[k] for k, c in f.items() if k in self.idf}
        size = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {k: x / size for k, x in v.items()}

    def closest(self, text, limit, skip=(), least=0.05):
        q = self.weigh(features(text))
        scored = []
        for i, v in enumerate(self.vectors):
            if i in skip:
                continue
            s = sum(x * v.get(k, 0.0) for k, x in q.items())
            if self.pairs[i].get("fixed"):
                s *= 1.25                       # your own corrections count more
            if s > least:
                scored.append((s, i))
        best = [i for _, i in sorted(scored, reverse=True)[:limit]]
        return best[::-1]                       # the best match goes last


def core_examples(pairs, limit=CORE_EXAMPLES):
    """An even spread over all pairs; it only changes when the data changes."""
    usable = [i for i, p in enumerate(pairs)
              if len(p["me"]) <= 300 and sum(map(len, p["friend"])) <= 400]
    if len(usable) <= limit:
        return usable
    step = len(usable) / limit
    return [usable[int(i * step)] for i in range(limit)]


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

READ_PROMPT = """This is a screenshot of a one-to-one chat app. List every message bubble from top to bottom.

side: "right" if the bubble sits on the right (written by the owner of the phone), "left" if it sits on the left (written by the other person).
kind: "video" if the bubble is a shared video (a preview picture, often with a play button or a creator name), otherwise "text".
text: for text, exactly what the bubble says. Keep spelling mistakes, slang, lowercase, punctuation and every emoji. Do not correct, translate or shorten anything. For a video, its visible caption; if there is none, describe the preview picture in up to 10 words.

Leave out everything that is not a message: times, dates, "read" or "delivered", the contact name, the status bar, the keyboard, reaction badges. If a bubble quotes an earlier message, give only the new text. Skip photos, stickers and voice messages without text."""

READ_SCHEMA = {
    "type": "object",
    "properties": {"messages": {"type": "array", "items": {
        "type": "object",
        "properties": {"side": {"type": "string", "enum": ["left", "right"]},
                       "kind": {"type": "string", "enum": ["text", "video"]},
                       "text": {"type": "string"}},
        "required": ["side", "kind", "text"]}}},
    "required": ["messages"],
}

VOICE_PROMPT = """Below are real chat excerpts between {friend} and a friend ("Me"). Describe how {friend} comes across in text, so that a writer could imitate the voice.

Only describe what these messages show. Be concrete and short, and quote {friend}'s own words where that helps. Do not guess at a biography. Leave out health, religion, politics, sexuality, money, addresses and phone numbers, even if they come up.

tone: how {friend} sounds in general, 1 or 2 sentences
humor: what kind of jokes or teasing, 1 or 2 sentences
reactions: how {friend} reacts to good news, bad news, plans and questions, 2 or 3 sentences
videos: what kind of videos {friend} sends and what they write with them, 1 sentence, empty if none
topics: things {friend} likes to talk about
sayings: words or phrases typical for {friend}, copied exactly
never: things {friend} would not write

Excerpts:
{excerpts}"""

VOICE_PARTS = [("tone", "Tone"), ("humor", "Humor"), ("reactions", "Reactions"), ("videos", "Videos"),
               ("topics", "Topics"), ("sayings", "Typical phrases"), ("never", "Would not write")]
VOICE_SCHEMA = {
    "type": "object",
    "properties": {k: ({"type": "array", "items": {"type": "string"}} if k in ("topics", "sayings", "never")
                       else {"type": "string"}) for k, _ in VOICE_PARTS},
    "required": [k for k, _ in VOICE_PARTS],
}

CHAT_PROMPT = """You are an AI that imitates how {friend} texts. You are in a private chat with a friend of {friend}, who knows that you are an imitation. Write the next message the way {friend} would.

How {friend} writes, measured from real messages:
{facts}
{voice}
Rules:
- Output only the message text. Each line is sent as its own message. Never more than {max_lines} line(s).
- Use the language {friend} uses in the examples.
- Text like {friend}, not like an assistant: no lists, no explanations nobody asked for, no offers to help. Short, casual or lazy answers are fine if {friend} answers that way.
- Know only what the examples and this chat say. If asked about something in {friend}'s life that is not in there, dodge it the way {friend} would. Do not make up events, plans or promises.
- Notes in square brackets are about shared TikToks. You cannot watch them, you only know what the note says. Never write square brackets or links yourself.
- If the person seriously asks whether you are the real {friend} or a human, say clearly that you are an AI imitation.
- If the person seems to be in danger or in real distress, stop imitating, say so, and tell them to reach a real person they trust or emergency services.
{now}
The first exchanges below are old excerpts that only show the style. They are over; do not treat their topics or plans as current. The current chat starts at "{marker}"."""

MARKER = "[new chat]"


def excerpts(segments, friend, budget=9000):
    """Evenly spread stretches of conversation that fit into the model's memory."""
    blocks = []
    for segment in segments:
        turns = to_turns(segment)
        for i in range(0, len(turns), 8):
            blocks.append("\n".join(
                "%s: %s" % (friend if t["side"] == "friend" else "Me",
                            " / ".join(t["lines"] + ["[TikTok: %s]" % (v or "unknown") for v in t["videos"]]))
                for t in turns[i:i + 8]))
    total = sum(len(b) + 2 for b in blocks)
    if total > budget:
        keep = max(1, int(len(blocks) * budget / total))
        step = len(blocks) / keep
        blocks = [blocks[int(i * step)] for i in range(keep)]
    return "\n\n".join(blocks)[:budget + 1000]


def voice_text(v):
    out = []
    for key, title in VOICE_PARTS:
        x = v.get(key, "")
        x = ", ".join(one_line(str(i)) for i in x if str(i).strip()) if isinstance(x, list) else one_line(str(x))
        if x:
            out.append("%s: %s" % (title, x))
    return "\n".join(out)


def title_of(video):
    return one_line(" ".join(x for x in (video.get("title"), video.get("note")) if x))


def as_text(turn):
    """One turn of the running chat the way the model gets to see it."""
    lines = list(turn["lines"])
    video = turn.get("video")
    if video:
        lines.append(video_note(title_of(video)) if turn["who"] == "me" else "[TikTok: %s]" % (title_of(video) or "a video"))
    return "\n".join(lines)


def build_chat(state, know, video=None, own=False):
    """Everything the model needs to write the next message."""
    friend = state["friend"] or "my friend"
    stats, pairs = know.stats, know.pairs
    max_lines = max(1, min(6, stats["bubbles_long"]))
    chat = state["chat"][-HISTORY_TURNS:]
    last = as_text(chat[-1]) if chat else ""
    core = core_examples(pairs)
    close = know.finder.closest(last, CLOSE_EXAMPLES, skip=set(core)) if pairs else []
    now = ""
    if video:
        about = title_of(video)
        now = "\nRight now you are sending a TikTok%s together with your message. " % (" about: " + about if about else "")
        now += "It is attached automatically. " + ("Write one very short message to go with it." if own
                                                    else "Answer the person, and mention the TikTok only if {friend} would.").format(friend=friend)
        if know.with_video:
            now += " With earlier videos %s wrote: %s." % (friend, " | ".join(list(dict.fromkeys(know.with_video))[-6:]))
        now += "\n"
    voice = state["voice"].strip()
    messages = [{"role": "system", "content": CHAT_PROMPT.format(
        friend=friend, marker=MARKER, max_lines=1 if own else max_lines, now=now,
        facts="\n".join("- " + s.replace("than you do", "than others do") for s in describe(stats)),
        voice=("\nWhat %s is like in chats:\n%s\n" % (friend, voice)) if voice else "")}]
    for i in core + close:
        messages.append({"role": "user", "content": pairs[i]["me"]})
        messages.append({"role": "assistant", "content": "\n".join(pairs[i]["friend"])})
    live = []
    for turn in chat:
        role = "user" if turn["who"] == "me" else "assistant"
        if live and live[-1]["role"] == role:
            live[-1]["content"] += "\n" + as_text(turn)
        else:
            live.append({"role": role, "content": as_text(turn)})
    if own:
        live.append({"role": "user", "content": "[no message, you text first]"})
    if live[0]["role"] == "assistant":
        live.insert(0, {"role": "user", "content": MARKER})
    else:
        live[0]["content"] = MARKER + "\n" + live[0]["content"]
    return messages + live, 1 if own else max_lines


def tidy_reply(raw, friend, stats, max_lines):
    """Split into messages and enforce habits that small models forget."""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    text = re.sub(r"\[[^\]\n]*(?:\]|$)|https?://\S+", "", text, flags=re.M)
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if friend:
            line = re.sub(r"^%s\s*:\s*" % re.escape(friend), "", line, flags=re.I)
        if len(line) > 1 and line[0] in "\"“„" and line[-1] in "\"”“":
            line = line[1:-1].strip()
        if line:
            lines.append(line)
    lines = lines[:max_lines]
    if stats and stats["count"] >= 15:
        if stats["period"] < 0.08:
            lines = [re.sub(r"(?<!\.)\.$", "", x) for x in lines]
        if stats["all_lower"] > 0.92:
            lines = [x if x.isupper() and len(x) > 2 else x.lower() for x in lines]
        elif stats["lower_start"] > 0.92:
            lines = [x[:1].lower() + x[1:] for x in lines]
        if not stats["emojis"]:
            lines = [EMOJI.sub("", x).strip() for x in lines]
    return [x for x in lines if x]


def parse_messages(raw):
    """Read the model's JSON; if it was cut off, keep every complete message."""
    try:
        found = json.loads(raw).get("messages", [])
    except (ValueError, AttributeError):
        found = []
        for m in re.finditer(r'\{[^{}]*\}', raw):
            try:
                found.append(json.loads(m.group()))
            except ValueError:
                pass
    out = []
    for m in found if isinstance(found, list) else []:
        if not isinstance(m, dict) or m.get("side") not in ("left", "right"):
            continue
        text = str(m.get("text", "")).strip()
        kind = "video" if m.get("kind") == "video" else "text"
        if not text and kind == "text":
            continue
        item = {"side": "me" if m["side"] == "right" else "friend", "kind": kind, "text": text}
        # Small models sometimes get stuck repeating one line.
        if len(out) >= 3 and all(o == item for o in out[-3:]):
            continue
        out.append(item)
    return out


# --------------------------------------------------------------------------
# TikToks: links the imitation can send
# --------------------------------------------------------------------------

TIKTOK = re.compile(r"https?://(?:[a-z]+\.)?tiktokv?\.com/[^\s\"'<>]+", re.I)
ASKS = re.compile(r"\b(tik ?toks?|tts?|videos?|clips?|vids?)\b", re.I)
WANTS = re.compile(r"\b(send|show|give|got|more|another|one|schick\w*|send\w*|zeig\w*|gib|hast|mehr|noch|neue\w*|any)\b", re.I)
COVER_HOST = re.compile(r"(^|\.)(tiktok|tiktokcdn|tiktokcdn-us|tiktokcdn-eu|ibyteimg|byteimg)\.com$")


def link_id(url):
    m = re.search(r"/(?:video|photo|v)/(\d{8,})", url)
    return m.group(1) if m else re.sub(r"[?#].*$", "", url).rstrip("/").rsplit("/", 1)[-1][:40]


def pick_video(state, text):
    """The best-fitting link that was not sent recently, otherwise any of them."""
    recent = [t["video"]["id"] for t in state["chat"] if t["who"] == "bot" and t.get("video")]
    pool = [v for v in state["videos"] if v["id"] not in recent[-60:]]
    if not pool:
        old = set(recent[-(len(state["videos"]) // 2):]) if len(state["videos"]) > 1 else set()
        pool = [v for v in state["videos"] if v["id"] not in old]
    if not pool:
        return None
    if text:
        described = [{"me": " ".join((title_of(v), v.get("context", ""))), "friend": []} for v in pool]
        best = Finder(described).closest(text, 1, least=0.18)
        if best:
            return pool[best[0]]
    return random.choice(pool)


def fetch(url, limit):
    """The only function that reaches the internet."""
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.read(limit), r.headers.get("Content-Type", "")


def look_up(video, covers):
    """Ask TikTok for the title and cover of one link. Only runs when you press the button."""
    tries = [video["url"]]
    if video["id"].isdigit():
        tries.append("https://www.tiktok.com/@tiktok/video/" + video["id"])
    for url in tries:
        try:
            d = json.loads(fetch("https://www.tiktok.com/oembed?url=" + urllib.parse.quote(url, safe=""), 500000)[0])
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or not (d.get("title") or d.get("author_name")):
            continue
        video["title"] = one_line(str(d.get("title") or d["author_name"]))[:300]
        video["author"] = one_line(str(d.get("author_name") or ""))[:80]
        cover = urllib.parse.urlsplit(str(d.get("thumbnail_url") or ""))
        if cover.scheme == "https" and COVER_HOST.search(cover.hostname or ""):
            try:
                data, kind = fetch(cover.geturl(), 2000000)
                if kind.startswith("image/"):
                    covers.mkdir(parents=True, exist_ok=True)
                    (covers / re.sub(r"\W", "_", video["id"])).write_bytes(data)
                    video["cover"] = True
            except OSError:
                pass
        return


# --------------------------------------------------------------------------
# Ollama, on this computer only
# --------------------------------------------------------------------------

class Problem(Exception):
    """Something the person can fix; the text is shown on the page."""


class Ollama:
    def __init__(self, port):
        self.base = "http://127.0.0.1:%d" % port
        # Ignore system proxy settings, so nothing is ever routed elsewhere.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.skills = {}

    def call(self, path, body=None, timeout=1800):
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except (ValueError, AttributeError):
                pass
            raise Problem("Ollama reported: %s" % str(detail)[:300])
        except (urllib.error.URLError, OSError, ValueError) as e:
            if "timed out" in str(e):
                raise Problem("The model took too long. Try a smaller one, such as qwen3-vl:4b-instruct.")
            raise Problem("Ollama is not answering. Start the Ollama app and try again.")

    def models(self):
        out = []
        for m in self.call("/api/tags", timeout=5).get("models", []):
            name = m.get("name", "")
            if not name or name.endswith("cloud") or m.get("remote_host") or m.get("remote_model"):
                continue                        # cloud models would send the chats away
            key = (name, m.get("digest"))
            if key not in self.skills:
                try:
                    info = self.call("/api/show", {"model": name}, timeout=20)
                except Problem:
                    continue
                self.skills[key] = info.get("capabilities") or ["completion"]
            skills = self.skills[key]
            if "completion" in skills:
                out.append({"name": name, "vision": "vision" in skills, "thinking": "thinking" in skills})
        return out

    def chat(self, model, messages, schema=None, **options):
        known = {m["name"]: m for m in self.models()}
        if model not in known:
            raise Problem("Pick a model that is installed on this computer.")
        body = {"model": model, "messages": messages, "stream": False, "keep_alive": "30m",
                "options": dict({"num_ctx": NUM_CTX}, **options)}
        if known[model]["thinking"]:
            body["think"] = False
        if schema:
            body["format"] = schema
        return self.call("/api/chat", body).get("message", {}).get("content", "")


# --------------------------------------------------------------------------
# Saved data
# --------------------------------------------------------------------------

EMPTY = {"friend": "", "username": "", "pfp": "", "theme": "dark", "color": "#3a66e8", "phone": True, "reader": "", "talker": "", "shots": [],
         "voice": "", "fixes": [], "chat": [], "videos": [], "rate": "auto", "own": "off", "next_at": 0}
RATES = {"auto": None, "never": 0.0, "some": 0.15, "lots": 0.4}
OWN = {"off": 0, "hour": 3600, "ten": 600}      # seconds between videos sent unprompted


class Store:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.file = self.folder / "state.json"
        self.covers = self.folder / "covers"
        self.lock = threading.RLock()
        self.state = json.loads(json.dumps(EMPTY))
        if self.file.exists():
            try:
                self.state.update(json.loads(self.file.read_text("utf-8")))
            except ValueError:
                broken = self.file.with_suffix(".broken.json")
                shutil.copy(self.file, broken)
                print("Could not read the saved data. A copy is in", broken)

    def save(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), "utf-8")
        os.replace(tmp, self.file)

    def wipe(self):
        self.state = json.loads(json.dumps(EMPTY))
        for f in self.folder.glob("state*"):
            f.unlink()
        shutil.rmtree(self.covers, ignore_errors=True)


class Knowledge:
    """Everything worked out from the messages; rebuilt only when they change."""
    def __init__(self, shots, fixes):
        self.segments = merge_shots([s for s in shots if not s.get("export")])
        for s in shots:
            if s.get("export"):
                self.segments += split_by_time(s["messages"])
        self.stats = measure(self.segments)
        self.pairs = reply_pairs(self.segments) + [
            {"me": f["me"], "friend": f["friend"], "fixed": True} for f in fixes]
        self.finder = Finder(self.pairs)
        turns = [t for s in self.segments for t in to_turns(s) if t["side"] == "friend"]
        shared = [t for t in turns if t["videos"]]
        self.video_rate = len(shared) / len(turns) if turns else 0.0
        self.with_video = [x for t in shared for x in t["lines"] if len(x) <= 80]
        self.comment_rate = share(shared, lambda t: t["lines"]) if len(shared) >= 3 else 0.4


class App:
    def __init__(self, store, ollama):
        self.store, self.ollama = store, ollama
        self.busy = threading.Lock()            # one model call at a time
        self.known = (None, None)

    def know(self):
        with self.store.lock:
            s = self.store.state
            key = json.dumps([s["shots"], s["fixes"]])
            if self.known[0] != key:
                self.known = (key, Knowledge(s["shots"], s["fixes"]))
            return self.known[1]

    def ready(self):
        know = self.know()
        if not know.stats or not know.stats["count"]:
            raise Problem("Add messages from your friend first.")
        return know

    # What the page shows ---------------------------------------------------
    def view(self):
        with self.store.lock:
            know = self.know()
            out = dict(self.store.state)
            out["shots"] = []
            for s in sorted(self.store.state["shots"], key=lambda x: natural_key(x["name"])):
                rows = [dict(m, i=i) for i, m in enumerate(s["messages"])]
                out["shots"].append(dict(s, messages=rows[-SHOWN:], total=len(rows)))
            out = json.loads(json.dumps(out))
        stats = know.stats
        out["facts"] = describe(stats)
        if know.video_rate:
            out["facts"].append("Sends a TikTok in %s of turns." % pct(know.video_rate))
        out["learned_rate"] = pct(know.video_rate)
        out["count"] = {"friend": stats["count"] if stats else 0, "me": stats["mine"] if stats else 0,
                        "pairs": len(know.pairs)}
        try:
            out["models"], out["ollama"] = self.ollama.models(), True
        except Problem:
            out["models"], out["ollama"] = [], False
        names = [m["name"] for m in out["models"]]
        vision = [m["name"] for m in out["models"] if m["vision"]]
        vision.sort(key=lambda n: ("instruct" not in n, n))
        if out["reader"] not in vision:
            out["reader"] = vision[0] if vision else ""
        if out["talker"] not in names:
            out["talker"] = out["reader"] or (names[0] if names else "")
        return out

    def chosen(self, which):
        model = self.view()[which]
        if not model:
            raise Problem("No model that can read images is installed. Run: ollama pull qwen3-vl:4b-instruct"
                          if which == "reader" else "No model is installed. Run: ollama pull qwen3-vl:4b-instruct")
        return model

    # Setup -----------------------------------------------------------------
    def settings(self, b):
        with self.store.lock:
            s = self.store.state
            for key, size in (("friend", 80), ("username", 80), ("reader", 120), ("talker", 120), ("voice", 20000)):
                if key in b:
                    s[key] = str(b[key]).strip()[:size]
            s["username"] = s["username"].lstrip("@")
            if "pfp" in b and re.match(r"data:image/jpeg;base64,[A-Za-z0-9+/=]*$|$", str(b["pfp"])) and len(b["pfp"]) < 400000:
                s["pfp"] = b["pfp"]
            for key, allowed in (("theme", ("dark", "light")), ("rate", RATES), ("own", OWN)):
                if b.get(key) in allowed:
                    s[key] = b[key]
            if re.fullmatch(r"#[0-9a-f]{6}", str(b.get("color", "")).lower()):
                s["color"] = b["color"].lower()
            if isinstance(b.get("phone"), bool):
                s["phone"] = b["phone"]
            if "own" in b:
                self.plan_next()
            self.store.save()

    def read_shot(self, b):
        image = str(b.get("image", ""))
        if not image:
            raise Problem("This picture could not be opened.")
        model = self.chosen("reader")
        with self.busy:
            raw = self.ollama.chat(model, [{"role": "user", "content": READ_PROMPT, "images": [image]}],
                                   schema=READ_SCHEMA, temperature=0, num_predict=3000)
        messages = parse_messages(raw)
        if not messages:
            raise Problem("No messages found in this picture.")
        with self.store.lock:
            self.store.state["shots"].append({"id": uuid.uuid4().hex[:12],
                                              "name": str(b.get("name", "screenshot"))[:200], "messages": messages})
            self.store.save()

    def import_chat(self, b):
        """One chat out of TikTok's data export; the page never sends the other chats."""
        who = str(b.get("name", "")).strip()[:80]
        items = [m for m in b.get("messages", []) if isinstance(m, dict)]
        if items and all(isinstance(m.get("at"), (int, float)) for m in items):
            if items[0]["at"] > items[-1]["at"]:
                items.reverse()
            items.sort(key=lambda m: m["at"])
        messages = []
        for m in items:
            text, side = str(m.get("text", "")).strip()[:4000], "friend" if m.get("friend") else "me"
            for url in TIKTOK.findall(text):
                messages.append({"side": side, "kind": "video", "text": "", "url": url, "at": m.get("at")})
            text = re.sub(r"https?://\S+", "", text).strip()
            if text:
                messages.append({"side": side, "kind": "text", "text": text, "at": m.get("at")})
        if not messages:
            raise Problem("This chat has no messages.")
        with self.store.lock:
            s = self.store.state
            name = "TikTok chat with " + who
            s["shots"] = [x for x in s["shots"] if x["name"] != name]
            s["shots"].append({"id": uuid.uuid4().hex[:12], "name": name, "export": True, "messages": messages})
            s["username"] = s["username"] or who
            for i, m in enumerate(messages):
                if m["side"] == "friend" and m["kind"] == "video":
                    near = [x["text"] for x in messages[max(0, i - 1):i + 2] if x["kind"] == "text"
                            and (not m["at"] or abs(x["at"] - m["at"]) < 3600)]
                    self.keep_link(m["url"], context=one_line(" ".join(near))[:300])
            self.store.save()

    def edit_message(self, b):
        with self.store.lock:
            for s in self.store.state["shots"]:
                if s["id"] != b.get("id"):
                    continue
                if b.get("swap"):
                    for m in s["messages"]:
                        m["side"] = "friend" if m["side"] == "me" else "me"
                i = b.get("i")
                if isinstance(i, int) and 0 <= i < len(s["messages"]):
                    text = str(b.get("text", "")).strip()[:4000]
                    if b.get("flip"):
                        s["messages"][i]["side"] = "friend" if s["messages"][i]["side"] == "me" else "me"
                    elif b.get("remove") or not text:
                        del s["messages"][i]
                    else:
                        s["messages"][i]["text"] = text
            self.store.save()

    def drop_shot(self, b):
        with self.store.lock:
            self.store.state["shots"] = [s for s in self.store.state["shots"] if s["id"] != b.get("id")]
            self.store.save()

    def learn(self, b):
        know = self.ready()
        friend = self.store.state["friend"] or "my friend"
        prompt = VOICE_PROMPT.replace("{excerpts}", excerpts(know.segments, friend)).replace("{friend}", friend)
        model = self.chosen("talker")
        with self.busy:
            raw = self.ollama.chat(model, [{"role": "user", "content": prompt}],
                                   schema=VOICE_SCHEMA, temperature=0.3, num_predict=1000)
        try:
            text = voice_text(json.loads(raw))
        except (ValueError, AttributeError):
            raise Problem("The model did not finish the description. Try again.")
        with self.store.lock:
            self.store.state["voice"] = text
            self.store.save()

    # TikToks ---------------------------------------------------------------
    def keep_link(self, url, note="", context=""):
        vid = link_id(url)
        for v in self.store.state["videos"]:
            if v["id"] == vid:
                v["note"] = note or v.get("note", "")
                return
        self.store.state["videos"].append({"id": vid, "url": url, "note": note, "context": context})
        del self.store.state["videos"][:-1000]

    def add_links(self, b):
        found = 0
        with self.store.lock:
            for line in str(b.get("text", "")).splitlines():
                m = TIKTOK.search(line)
                if m:
                    self.keep_link(m.group(), note=one_line(line.replace(m.group(), " "))[:200])
                    found += 1
            if not found:
                raise Problem("No TikTok links found. They look like https://www.tiktok.com/@name/video/123 or https://vm.tiktok.com/abc")
            self.store.save()

    def drop_link(self, b):
        with self.store.lock:
            self.store.state["videos"] = [v for v in self.store.state["videos"] if v["id"] != b.get("id")]
            self.store.save()

    def titles(self, b):
        """Goes online for up to five links per call; the page repeats it until done."""
        with self.store.lock:
            todo = [dict(v) for v in self.store.state["videos"] if not v.get("title") and not v.get("asked")][:5]
        got = {}
        for v in todo:
            look_up(v, self.store.covers)
            v["asked"] = True
            got[v["id"]] = v
        with self.store.lock:
            self.store.state["videos"] = [dict(v, **got.get(v["id"], {})) for v in self.store.state["videos"]]
            if b.get("retry") or not todo:
                for v in self.store.state["videos"]:
                    v.pop("asked", None)
            self.store.save()

    def plan_next(self):
        gap = OWN[self.store.state["own"]]
        self.store.state["next_at"] = int(time.time() + gap * random.uniform(0.6, 1.5)) if gap else 0

    # Chat ------------------------------------------------------------------
    def write(self, know, video, own=False, again=False):
        with self.store.lock:
            messages, max_lines = build_chat(self.store.state, know, video, own)
            friend = self.store.state["friend"]
        model = self.chosen("talker")
        with self.busy:
            raw = self.ollama.chat(model, messages, temperature=0.95 if again else 0.8, top_p=0.9,
                                   num_predict=int(min(400, 60 + know.stats["words_long"] * max_lines * 4)))
        return tidy_reply(raw, friend, know.stats, max_lines)

    def post(self, lines, video=None, **more):
        entry = dict({"who": "bot", "lines": lines, "at": int(time.time())}, **more)
        if video:
            entry["video"] = {k: video.get(k, "") for k in ("id", "url", "title", "author", "note", "cover")}
        with self.store.lock:
            self.store.state["chat"].append(entry)
            if self.store.state["own"] != "off":
                self.plan_next()
            self.store.save()

    def say(self, b):
        again = bool(b.get("again"))
        know = self.ready()
        with self.store.lock:
            s = self.store.state
            chat = s["chat"]
            if again:
                while chat and chat[-1]["who"] == "bot":
                    chat.pop()
                if not chat:
                    raise Problem("There is no message to answer yet.")
            else:
                text = str(b.get("text", "")).strip()[:4000]
                if not text:
                    raise Problem("Write a message first.")
                entry = {"who": "me", "at": int(time.time())}
                link = TIKTOK.search(text)
                if link:
                    text = text.replace(link.group(), " ").strip()
                    known = [v for v in s["videos"] if v["id"] == link_id(link.group())]
                    entry["video"] = dict({"id": link_id(link.group()), "url": link.group()},
                                          **{k: known[0].get(k, "") for k in ("title", "author", "cover")} if known else {})
                entry["lines"] = [text] if text else []
                chat.append(entry)
            last = as_text(chat[-1])
            asked = not chat[-1].get("video") and ASKS.search(last) and WANTS.search(last)
            rate = RATES[s["rate"]]
            rate = know.video_rate if rate is None else rate
            video = pick_video(s, last) if s["videos"] and (asked or random.random() < rate) else None
            self.store.save()
        lines = self.write(know, video, again=again)
        if not lines and not video:
            raise Problem("The model sent an empty reply. Press Try again.")
        self.post(lines, video)

    def unprompted(self, b):
        """The friend sends a TikTok out of the blue. The page asks when next_at has passed."""
        with self.store.lock:
            s = self.store.state
            due = s["own"] != "off" and s["videos"] and s["next_at"] and time.time() >= s["next_at"]
            # Nobody keeps sending into silence: stop after two unanswered videos.
            if not due or [t.get("own") for t in s["chat"][-2:]] == [True, True]:
                return
            self.plan_next()
            self.store.save()
            video = pick_video(s, "")
        know = self.know()
        lines = []
        if know.stats and know.stats["count"] and random.random() < know.comment_rate:
            try:
                lines = self.write(know, video, own=True)
            except Problem:
                pass                            # the video still goes out without a comment
        self.post(lines, video, own=True)

    def fix(self, b):
        lines = [x.strip() for x in str(b.get("text", "")).splitlines() if x.strip()]
        with self.store.lock:
            chat = self.store.state["chat"]
            i = b.get("index")
            if not lines or not isinstance(i, int) or not 0 <= i < len(chat) or chat[i]["who"] != "bot":
                raise Problem("Nothing to save.")
            chat[i].update(lines=lines, fixed=True)
            if i and chat[i - 1]["who"] == "me":
                me = as_text(chat[i - 1])
                fixes = [f for f in self.store.state["fixes"] if f["me"] != me]
                self.store.state["fixes"] = fixes + [{"me": me, "friend": lines}]
            self.store.save()

    def clear(self, b):
        with self.store.lock:
            self.store.state["chat"] = []
            self.store.save()

    def wipe(self, b):
        with self.store.lock:
            self.store.wipe()


# --------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------

PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="friendbot">
<title>friendbot</title>
<link rel="icon" href="data:,">
<style>
:root{
  --stage:#000; --panel:#141417; --sheet:#25252b; --ink:#f4f4f6; --soft:#a6a6b0; --line:#303038;
  --me:#3a66e8; --onme:#fff; --link:#93b2ff; --warn:#ffc58f; --warnbg:#3a2716; color-scheme:dark;
  --head:Bahnschrift,"DIN Alternate","Segoe UI Variable Display","Segoe UI",system-ui,sans-serif;
  --body:"Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,Roboto,sans-serif;
}
[data-theme=light]{
  --stage:#fff; --panel:#f3f3f6; --sheet:#e6e6ec; --ink:#17171c; --soft:#5f5f6a; --line:#d6d6de;
  --link:#2c52c8; --warn:#7a3a08; --warnbg:#fdeedd; color-scheme:light;
}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{background:var(--stage);color:var(--ink);font:15px/1.5 var(--body);display:grid;grid-template-columns:minmax(330px,400px) 1fr}
body.closed{grid-template-columns:1fr} body.closed #work{display:none}
h1,h2{font-family:var(--head);font-weight:600;margin:0;line-height:1.2}
h1{font-size:24px} h2{font-size:17px}
p{margin:0 0 10px} .soft{color:var(--soft)} .small{font-size:13px}
button,input,select,textarea{font:inherit;color:inherit}
button{background:none;border:1px solid var(--line);border-radius:8px;padding:7px 12px;cursor:pointer}
button:hover:not(:disabled){border-color:var(--link)}
button:disabled{opacity:.45;cursor:default}
button.text{border:0;padding:2px 4px;color:var(--soft)} button.text:hover:not(:disabled){color:var(--link)}
input[type=text],select,textarea{width:100%;background:var(--sheet);border:1px solid transparent;border-radius:8px;padding:8px 10px}
select{appearance:auto}
textarea{resize:vertical}
:focus-visible{outline:2px solid var(--link);outline-offset:2px}
label{display:block;font-size:13px;color:var(--soft);margin-bottom:4px}
code{font-family:Consolas,ui-monospace,monospace;font-size:13px;background:var(--sheet);color:var(--ink);border-radius:4px;padding:2px 6px;user-select:all;overflow-wrap:anywhere}
.pick{position:relative;cursor:pointer} .pick input{position:absolute;opacity:0;width:1px;height:1px}
.pick:focus-within{outline:2px solid var(--link);outline-offset:2px}

#work{overflow-y:auto;padding:22px 22px 40px;background:var(--panel)}
#work section{margin-top:28px} #work section>h2{margin-bottom:10px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.field{margin-top:12px}
.note{background:var(--warnbg);color:var(--warn);border-radius:8px;padding:10px 12px;margin-top:14px;overflow-wrap:anywhere}
.note ol{margin:0 0 8px;padding-left:20px} .note li{margin:6px 0}
.who{display:grid;grid-template-columns:auto 1fr;gap:16px;align-items:center}
.who .face{width:84px;height:84px;font-size:36px}
#drop{display:block;border:1.5px dashed var(--soft);border-radius:12px;padding:20px 16px;text-align:center;color:var(--ink);font-size:15px;margin:0}
#drop.over{background:var(--sheet);border-color:var(--link)}
#queue{margin-top:8px} #queue div{padding:3px 0;overflow-wrap:anywhere} #queue .bad{color:var(--warn)}
details{border-top:1px solid var(--line)} details:last-child{border-bottom:1px solid var(--line)}
summary{cursor:pointer;padding:9px 2px;overflow-wrap:anywhere}
.shot{padding:4px 0 14px}
.msg{display:flex;gap:2px;align-items:center;margin:4px 0}
.msg.me{flex-direction:row-reverse}
.msg [contenteditable]{max-width:74%;min-width:40px;padding:5px 10px;border-radius:12px;white-space:pre-wrap;overflow-wrap:anywhere;background:var(--sheet)}
.msg.me [contenteditable]{background:var(--me);color:var(--onme)}
.msg .tag{font-size:12px;color:var(--soft);padding:0 4px}
.msg button,.link button{border:0;padding:2px 7px;color:var(--soft)} .msg button:hover,.link button:hover{color:var(--link)}
.link{display:flex;justify-content:space-between;gap:8px;align-items:center;padding:3px 0}
.link span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
#facts{margin:0 0 12px;padding-left:18px} #facts li{margin:3px 0;overflow-wrap:anywhere}

.face{position:relative;flex:none;border-radius:50%;width:32px;height:32px;display:grid;place-items:center;font:600 14px/1 var(--head);color:#fff;background:hsl(var(--h,220) 42% 38%) center/cover;user-select:none}
/* Part of the avatar on purpose: this chat always shows that it is an imitation. */
.face.ai::after{content:"AI";position:absolute;right:-5px;bottom:-4px;font:700 9px/1 var(--head);background:var(--ink);color:var(--stage);border:2px solid var(--stage);border-radius:7px;padding:2px 3px}

#talk{display:grid;grid-template-rows:auto 1fr auto;height:100vh;height:100dvh;min-width:0}
#talk header{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:10px;padding:10px 18px;border-bottom:1px solid var(--line)}
#talk header>:last-child{justify-self:end} #talk header>:first-child{justify-self:start}
#top{border:0;display:flex;align-items:center;gap:12px;padding:4px 10px;text-align:left;min-width:0;max-width:52vw}
#top .face{width:42px;height:42px;font-size:18px}
#top b{display:block;font:600 17px/1.25 var(--head);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#top div:last-child{min-width:0} #top .soft{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#talk header button{white-space:nowrap}
#log{overflow-y:auto;padding:20px 18px}
#log .inner,#send form{max-width:640px;margin:0 auto}
.time{text-align:center;color:var(--soft);font-size:12px;margin:18px 0 12px}
.turn{display:grid;grid-template-columns:32px 1fr;gap:0 12px;margin:0 0 14px;align-items:end}
.turn.me{grid-template-columns:1fr}
.stack{display:flex;flex-direction:column;align-items:flex-start;gap:4px;min-width:0}
.turn.me .stack{align-items:flex-end}
.bub{max-width:min(82%,460px);padding:9px 14px;border-radius:20px;background:var(--sheet);white-space:pre-wrap;overflow-wrap:anywhere;font-size:16px;line-height:1.4}
.turn.me .bub{background:var(--me);color:var(--onme)}
.turn.bot .bub{border-bottom-left-radius:6px} .turn.me .bub{border-bottom-right-radius:6px}
.tools{grid-column:2;display:flex;gap:6px;min-height:24px;font-size:13px}
.turn.me .tools{grid-column:1;justify-content:flex-end}
@media (hover:hover){.tools{opacity:0} .turn:hover .tools,.tools:focus-within,.turn.last .tools{opacity:1}}
.turn textarea{max-width:460px}

.vid{position:relative;display:flex;flex-direction:column;justify-content:space-between;width:196px;height:310px;border-radius:14px;overflow:hidden;text-decoration:none;color:#fff;background:hsl(var(--h) 46% 30%);padding:14px}
.vid strong{font:600 23px/1.12 var(--head);display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:7;overflow:hidden;overflow-wrap:anywhere}
.vid .by{display:flex;gap:8px;align-items:center;font-size:13px;min-width:0} .vid .by span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.vid svg{flex:none;width:26px;height:26px;fill:#fff}
.vid img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}
.vid.pic{justify-content:flex-end;gap:6px}
.vid.pic::after{content:"";position:absolute;inset:45% 0 0;background:linear-gradient(transparent,rgba(0,0,0,.8))}
.vid.pic strong,.vid.pic .by{position:relative;z-index:1} .vid.pic strong{font:400 14px/1.35 var(--body);-webkit-line-clamp:3}

.dots{display:inline-flex;gap:5px;padding:14px}
.dots i{width:7px;height:7px;border-radius:50%;background:var(--soft);animation:dot 1.1s infinite} .dots i:nth-child(2){animation-delay:.15s} .dots i:nth-child(3){animation-delay:.3s}
@keyframes dot{0%,60%,100%{opacity:.35}30%{opacity:1}}
@media (prefers-reduced-motion:reduce){.dots i{animation:none}}
#send{padding:12px 18px 18px}
#send form{display:flex;align-items:flex-end;background:var(--sheet);border-radius:24px;padding:5px 5px 5px 8px}
#send form:focus-within{outline:2px solid var(--link)}
#send textarea{resize:none;max-height:150px;font-size:16px;background:none;border:0;outline:0;padding:8px}
#go{background:var(--me);border:0;border-radius:50%;width:40px;height:40px;padding:0;display:grid;place-items:center;flex:none}
#go svg{width:20px;height:20px;fill:var(--onme)}
#empty{max-width:380px;margin:14vh auto 0;color:var(--soft);text-align:center}
#empty .face{width:88px;height:88px;font-size:38px;margin:0 auto 18px} #empty .face.ai::after{font-size:12px}
#empty h2{color:var(--ink);font-size:21px;margin-bottom:8px}
body.phone #talk{align-self:center;justify-self:center;width:min(430px,calc(100% - 48px));height:min(calc(100dvh - 40px),900px);border:1px solid var(--line);border-radius:34px;overflow:hidden;background:var(--stage)}
body.phone{background:var(--panel)} body.phone #work{border-right:1px solid var(--line)}
body.phone #talk header{padding:12px;gap:2px} body.phone #talk header button{padding:6px 9px;font-size:13px} body.phone #talk header #top{padding:2px 6px;font-size:15px;max-width:230px}
.swatches{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.swatches button{width:32px;height:32px;border-radius:50%;padding:0;border:0} .swatches button[aria-pressed=true]{outline:2px solid var(--ink);outline-offset:3px}
.swatches input{width:44px;height:32px;padding:0;border:0;background:none;cursor:pointer}
label.check{display:flex;gap:8px;align-items:center;color:var(--ink);font-size:15px;cursor:pointer;margin:14px 0 0} label.check input{width:18px;height:18px;margin:0;accent-color:var(--me)}
@media (max-width:820px){
  body.phone #talk{width:100%;height:100dvh;border:0;border-radius:0} body.phone{background:var(--stage)}
  body{display:block} body:not(.closed) #talk{display:none} #work{height:100dvh;padding:18px 16px 32px}
  body #talk header{padding-top:calc(10px + env(safe-area-inset-top))} #send{padding-bottom:calc(14px + env(safe-area-inset-bottom))}
  body #work{padding-top:calc(18px + env(safe-area-inset-top));padding-bottom:calc(32px + env(safe-area-inset-bottom))}
  input[type=text],select,#work textarea{font-size:16px}
  #close{display:inline-block!important} #talk header{padding:10px 12px;gap:4px} #top{padding:4px}
}
</style>
</head>
<body>
<main id="work">
  <div class="row" style="justify-content:space-between"><h1>friendbot</h1>
    <div class="row"><button id="theme"></button><button id="close" style="display:none">Open chat</button></div></div>
  <p class="soft small" style="margin-top:6px">Runs on your own computer only.</p>
  <div id="setup" class="note" hidden></div>
  <div id="problem" class="note" role="alert" hidden></div>

  <section>
    <h2>Profile</h2>
    <div class="who">
      <label class="pick" title="Choose a picture" style="margin:0"><input type="file" id="pic" accept="image/*" aria-label="Profile picture"><span class="face" id="face"></span></label>
      <div>
        <label for="friend">Name</label><input type="text" id="friend" maxlength="80" autocomplete="off" placeholder="What you call them">
        <label for="username" style="margin-top:8px">Username</label><input type="text" id="username" maxlength="80" autocomplete="off" placeholder="@username">
      </div>
    </div>
    <div class="row small" style="margin-top:8px"><button class="text" id="picpick">Change picture</button><button class="text" id="picgone">Remove picture</button></div>
  </section>

  <section>
    <h2>Look</h2>
    <label for="mycolor">Color of your messages</label>
    <div class="swatches" id="swatches"></div>
    <label class="check"><input type="checkbox" id="phone"> Phone-size chat</label>
  </section>

  <section>
    <h2>1. Add your chats</h2>
    <label id="drop" class="pick"><input type="file" id="files" accept="image/*,.json,application/json" multiple>Drop screenshots here, or click to choose them</label>
    <p class="soft small" style="margin-top:8px">One-to-one chats, your messages on the right. Overlapping screenshots are joined. A TikTok data export (JSON) works too and also brings the video links.</p>
    <div id="chats" hidden class="field"><label for="which">Which chat is it?</label><div class="row" style="flex-wrap:nowrap"><select id="which"></select><button id="take">Import</button></div></div>
    <div id="queue" class="small" aria-live="polite"></div>
  </section>

  <section>
    <h2>2. Check who said what</h2>
    <p class="soft small" id="counts"></p>
    <div id="shots"></div>
  </section>

  <section>
    <h2>3. Learn the voice</h2>
    <ul id="facts" class="small"></ul>
    <button id="learn">Describe the voice</button>
    <div id="voicebox" hidden class="field">
      <label for="voice">What the model noticed. Edit it freely, it steers the replies.</label>
      <textarea id="voice" rows="10"></textarea>
    </div>
  </section>

  <section>
    <h2>4. TikToks they send</h2>
    <label for="links">Paste links, one per line. Add a few words after a link so it gets sent at a fitting moment.</label>
    <textarea id="links" rows="3" placeholder="https://vm.tiktok.com/… cat falls off the shelf"></textarea>
    <div class="row" style="margin-top:8px"><button id="addlinks">Add links</button><button id="titles">Get titles and covers online</button></div>
    <p class="soft small" id="titlesnote" style="margin-top:8px">The second button is the only thing here that goes online. It sends the links to tiktok.com, nothing else.</p>
    <div class="field"><label for="rate">In replies</label><select id="rate">
      <option value="auto"></option><option value="some">Now and then</option><option value="lots">A lot</option><option value="never">Never</option></select></div>
    <div class="field"><label for="own">Out of the blue, while this page is open</label><select id="own">
      <option value="off">Never</option><option value="hour">About every hour</option><option value="ten">About every 10 minutes</option></select></div>
    <div id="library" class="field"></div>
  </section>

  <section>
    <h2>Models</h2>
    <label for="reader">Reads screenshots</label><select id="reader"></select>
    <div class="field"><label for="talker">Chats</label><select id="talker"></select></div>
  </section>

  <section id="phonebox" hidden>
    <h2>On your phone</h2>
    <p class="soft small">Open this link on your phone while it is in the same Wi-Fi. Anyone with the link can read this chat, so keep it to yourself.</p>
    <div id="phonelinks"></div>
  </section>

  <section>
    <h2>Your data</h2>
    <p class="soft small">Screenshots are not saved. Messages, links, profile and this chat are stored in <span id="folder" style="overflow-wrap:anywhere"></span></p>
    <div class="row"><button id="wipe">Delete everything</button><span id="wipeask" hidden>Sure? <button id="wipeyes">Yes, delete</button> <button id="wipeno">Keep</button></span></div>
  </section>
</main>

<div id="talk">
  <header>
    <button id="panel"></button>
    <button id="top" title="Edit profile"></button>
    <button id="clear">Clear chat</button>
  </header>
  <div id="log" aria-live="polite"><div class="inner"></div></div>
  <div id="send"><form>
    <textarea id="text" rows="1" aria-label="Message" placeholder="Message, or paste a TikTok link"></textarea>
    <button id="go" aria-label="Send"><svg viewBox="0 0 24 24"><path d="M3 20.5 22 12 3 3.500v6.600L15 12 3 13.900z"/></svg></button>
  </form></div>
</div>

<script>
const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
let S = null, waiting = false, fixing = -1, learning = false, asking = false, found = [];
const queue = []; let reading = false; const open = new Set();

async function api(path, body) {
  let r;
  try {
    r = await fetch('/api/' + path, body === undefined ? {} :
      {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Friendbot': '1'}, body: JSON.stringify(body)});
  } catch { throw new Error('No connection to friendbot. Check that it is still running on your computer.'); }
  const d = await r.json();
  if (d.error) throw new Error(d.error);
  S = d; return d;
}
function problem(text) {
  $('problem').hidden = !text; $('problem').textContent = text || '';
  if (text) { document.body.classList.remove('closed'); drawPanel(); $('problem').scrollIntoView({block: 'nearest'}); }
}
async function run(path, body) { try { problem(''); await api(path, body); return true; } catch (e) { problem(e.message); return false; } finally { draw(); } }

const hue = s => [...String(s)].reduce((h, c) => (h * 31 + c.codePointAt(0)) % 360, 7);
const nick = () => S.friend || (S.username ? '@' + S.username : 'Your friend');
function dress(node) {
  node.style.setProperty('--h', hue(nick()));
  node.style.backgroundImage = S.pfp ? `url(${S.pfp})` : '';
  node.textContent = S.pfp ? '' : [...nick().replace('@', '')][0].toUpperCase();
  return node;
}
const face = () => dress(el('div', {className: 'face ai', title: 'AI imitation'}));

function drawPanel() { $('log').scrollTop = $('log').scrollHeight; $('panel').textContent = document.body.classList.contains('closed') ? 'Setup' : 'Hide setup'; }
function put(id, value) { if (document.activeElement !== $(id)) $(id).value = value; }
function draw() {
  if (!S) return;
  document.documentElement.dataset.theme = S.theme;
  $('theme').textContent = S.theme === 'dark' ? 'Light mode' : 'Dark mode';
  dress($('face')); $('picgone').hidden = !S.pfp; $('picpick').textContent = S.pfp ? 'Change picture' : 'Add a picture';
  const names = el('div', {}, el('b', {textContent: nick()}), el('div', {className: 'soft small', textContent: S.friend && S.username ? `AI imitation, @${S.username}` : 'AI imitation'}));
  $('top').replaceChildren(face(), names);
  put('friend', S.friend); put('username', S.username ? '@' + S.username : ''); put('voice', S.voice); put('rate', S.rate); put('own', S.own);
  $('rate').options[0].textContent = `As often as they really do (${S.learned_rate} of turns)`;
  $('folder').textContent = S.folder;
  $('phonebox').hidden = !S.links.length;
  $('phonelinks').replaceChildren(...S.links.map(x => el('p', {}, el('code', {textContent: x}))));
  for (const key of ['reader', 'talker']) {
    const list = S.models.filter(m => key === 'talker' || m.vision);
    $(key).replaceChildren(...(list.length ? list : [{name: ''}]).map(m =>
      el('option', {value: m.name, textContent: m.name || 'None installed', selected: m.name === S[key]})));
  }
  drawLook(); drawPanel(); drawSetup(); drawShots(); drawVideos(); drawChat();
  $('facts').replaceChildren(...S.facts.map(f => el('li', {textContent: f})));
  $('learn').disabled = learning || !S.count.friend || !S.talker;
  $('learn').textContent = learning ? 'Reading your chats…' : S.voice ? 'Describe the voice again' : 'Describe the voice';
  $('voicebox').hidden = !S.voice;
}

const COLORS = {Blue: '#3a66e8', Green: '#1f8a5b', Orange: '#e0762b', Violet: '#7a4fd0', Yellow: '#f2c94c', Slate: '#56657a'};
function drawLook() {
  const c = S.color, n = parseInt(c.slice(1), 16), lin = v => (v /= 255) <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4;
  const light = .2126 * lin(n >> 16) + .7152 * lin(n >> 8 & 255) + .0722 * lin(n & 255);
  document.documentElement.style.setProperty('--me', c);
  document.documentElement.style.setProperty('--onme', light > .3 ? '#000' : '#fff');
  document.body.classList.toggle('phone', S.phone); $('phone').checked = S.phone;
  if (document.activeElement && document.activeElement.id === 'mycolor') return;
  const own = el('input', {type: 'color', id: 'mycolor', value: c, title: 'Any other color', onchange: e => { e.target.blur(); run('settings', {color: e.target.value}); }});
  $('swatches').replaceChildren(...Object.entries(COLORS).map(([name, hex]) => {
    const b = el('button', {title: name, ariaLabel: name, onclick: () => run('settings', {color: hex})});
    b.style.background = hex; b.setAttribute('aria-pressed', hex === c); return b;
  }), own);
}

function drawSetup() {
  const box = $('setup');
  if (S.ollama && S.reader) { box.hidden = true; return; }
  box.hidden = false;
  const pull = () => el('code', {textContent: 'ollama pull qwen3-vl:4b-instruct'});
  box.replaceChildren(S.ollama ? el('p', {}, 'Ollama is running, but no model that reads images is installed. Run this in a terminal: ', pull())
    : el('ol', {}, el('li', {textContent: 'Install Ollama from ollama.com and start it.'}), el('li', {}, 'Run this in a terminal: ', pull())),
    el('button', {textContent: 'Check again', onclick: () => run('state')}));
}

function drawShots() {
  const c = S.count, name = nick();
  $('counts').textContent = S.shots.length
    ? `${c.friend} texts from ${name}, ${c.me} from you, ${c.pairs} replies to learn from. Click a message to correct it, ⇄ to change who wrote it.`
    : 'The messages show up here after the first screenshot is read.';
  if ($('shots').contains(document.activeElement) && document.activeElement.isContentEditable) return;
  $('shots').replaceChildren(...S.shots.map(shot => {
    const edit = more => run('shot/edit', {id: shot.id, ...more});
    const fill = () => el('div', {className: 'shot'},
      el('div', {className: 'row small'}, el('button', {textContent: 'Swap all sides', onclick: () => edit({swap: true})}),
        el('button', {textContent: 'Remove', onclick: () => run('shot/drop', {id: shot.id})})),
      ...(shot.total > shot.messages.length ? [el('p', {className: 'soft small', textContent: `The newest ${shot.messages.length} of ${shot.total} messages:`, style: 'margin:10px 0 4px'})] : []),
      ...shot.messages.map(m => {
        const text = el('div', {contentEditable: 'plaintext-only', spellcheck: false, textContent: m.text});
        text.setAttribute('role', 'textbox'); text.setAttribute('aria-label', m.side === 'me' ? 'Your message' : name + "'s message");
        text.onblur = () => { const t = text.textContent.trim(); if (t && t !== m.text) { m.text = t; setTimeout(edit, 250, {i: m.i, text: t}); } };
        const tag = m.kind === 'video' ? [el('span', {className: 'tag', textContent: 'TikTok'})] : [];
        return el('div', {className: 'msg ' + m.side}, ...(m.kind === 'video' && !m.text ? [] : [text]), ...tag,
          el('button', {textContent: '⇄', title: 'Change who wrote it', ariaLabel: 'Change who wrote it', onclick: () => edit({i: m.i, flip: true})}),
          el('button', {textContent: '×', title: 'Remove message', ariaLabel: 'Remove message', onclick: () => edit({i: m.i, remove: true})}));
      }));
    const d = el('details', {open: open.has(shot.id)}, el('summary', {textContent: `${shot.name} (${shot.total})`}));
    if (d.open) d.append(fill());
    d.ontoggle = () => { if (d.open) { open.add(shot.id); if (d.children.length < 2) d.append(fill()); } else open.delete(shot.id); };
    return d;
  }));
}

function drawVideos() {
  const v = S.videos, left = v.filter(x => !x.title).length;
  $('titles').disabled = asking || !left;
  $('titles').textContent = asking ? 'Asking TikTok…' : 'Get titles and covers online';
  if (!v.length) { $('library').replaceChildren(el('p', {className: 'soft small', textContent: 'No links yet, so no TikToks get sent.'})); return; }
  const d = el('details', {open: open.has('videos')}, el('summary', {textContent: `${v.length} ${v.length === 1 ? 'link' : 'links'}, ${v.length - left} with a title`}),
    ...v.slice(-60).reverse().map(x => el('div', {className: 'link small'}, el('span', {textContent: x.note || x.title || x.url, title: x.url}),
      el('button', {textContent: '×', title: 'Remove link', ariaLabel: 'Remove link', onclick: () => run('links/drop', {id: x.id})}))));
  d.ontoggle = () => d.open ? open.add('videos') : open.delete('videos');
  $('library').replaceChildren(d);
}

const play = () => { const s = el('span'); s.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4.500v15L20 12z"/></svg>'; return s.firstChild; };
function card(v) {
  const words = v.title || v.note || '';
  const a = el('a', {className: 'vid' + (v.cover ? ' pic' : ''), href: v.url, target: '_blank', rel: 'noopener noreferrer', title: 'Watch on TikTok (opens the browser)'},
    el('strong', {textContent: words || 'TikTok'}), el('div', {className: 'by'}, play(), el('span', {textContent: v.author || 'Watch on TikTok'})));
  a.style.setProperty('--h', hue(v.id));
  if (v.cover) a.prepend(el('img', {src: '/cover/' + encodeURIComponent(v.id), alt: ''}));
  return a;
}

const clock = t => new Date(t * 1000).toLocaleString([], {weekday: 'short', hour: '2-digit', minute: '2-digit'});
function drawChat() {
  const inner = document.querySelector('#log .inner'), ready = S.count.friend > 0 && S.talker, name = nick();
  $('go').disabled = waiting || !ready; $('clear').disabled = waiting || !S.chat.length;
  if (!S.chat.length && !waiting) {
    inner.replaceChildren(el('div', {id: 'empty'}, face(), el('h2', {textContent: ready ? `Say something to ${name}` : 'No voice to imitate yet'}),
      el('p', {textContent: ready ? 'If a reply sounds off, press Fix and write what they would have said. Later replies use it as an example.'
        : 'Add screenshots of your chats in the setup. The chat opens as soon as the first messages are read.'})));
    return;
  }
  const last = S.chat.length - 1, out = [];
  S.chat.forEach((t, i) => {
    if (t.at && (!i || t.at - (S.chat[i - 1].at || 0) > 3600)) out.push(el('div', {className: 'time', textContent: clock(t.at)}));
    const bot = t.who === 'bot', stack = el('div', {className: 'stack'}), tools = el('div', {className: 'tools'});
    const turn = el('div', {className: 'turn ' + t.who + (i === last ? ' last' : '')}, ...(bot ? [face()] : []), stack);
    if (i === fixing) {
      const area = el('textarea', {rows: Math.max(2, t.lines.length + 1), value: t.lines.join('\n'), ariaLabel: `What ${name} would say`});
      setTimeout(() => area.focus());
      stack.append(area, el('div', {className: 'soft small', textContent: 'Each line is one message.'}), el('div', {className: 'row'},
        el('button', {textContent: 'Save fix', onclick: () => { fixing = -1; run('chat/fix', {index: i, text: area.value}); }}),
        el('button', {textContent: 'Cancel', onclick: () => { fixing = -1; draw(); }})));
    } else {
      stack.append(...t.lines.map(x => el('div', {className: 'bub', textContent: x})), ...(t.video ? [card(t.video)] : []));
      if (!waiting) {
        if (bot && t.lines.length) tools.append(el('button', {className: 'text', textContent: t.fixed ? 'Fixed, edit again' : 'Fix', onclick: () => { fixing = i; draw(); }}));
        if (i === last && !t.own) tools.append(el('button', {className: 'text', textContent: 'Try again', onclick: () => talk({again: true})}));
      }
      if (tools.children.length) turn.append(tools);
    }
    out.push(turn);
  });
  if (waiting) out.push(el('div', {className: 'turn bot', role: 'status', ariaLabel: `${name} is typing`}, face(), el('div', {className: 'stack'}, el('div', {className: 'bub dots'}, el('i'), el('i'), el('i')))));
  inner.replaceChildren(...out);
  $('log').scrollTop = $('log').scrollHeight;
}

async function talk(body) {
  if (waiting) return;
  waiting = true; fixing = -1;
  if (body.again) { while (S.chat.length && S.chat.at(-1).who === 'bot') S.chat.pop(); }
  else S.chat.push({who: 'me', lines: [body.text], at: Date.now() / 1000});
  draw();
  let failed = '';
  try { problem(''); await api('chat', body); } catch (e) { failed = e.message; try { await api('state'); } catch {} }
  waiting = false; draw(); if (failed) problem(failed); $('text').focus();
}

/* TikToks out of the blue */
let unread = 0;
setInterval(async () => {
  if (!S || waiting || fixing >= 0 || reading || S.own === 'off' || !S.next_at || Date.now() / 1000 < S.next_at) return;
  const before = S.chat.length;
  try { await api('unprompted', {}); } catch { return; }
  if (S.chat.length > before) { if (document.hidden) document.title = `(${++unread}) ${nick()}`; drawChat(); }
}, 5000);
document.addEventListener('visibilitychange', async () => {
  if (document.hidden) return;
  unread = 0; document.title = 'friendbot';
  /* A phone drops the connection when it locks; the reply was still saved. */
  if (S && !waiting && !reading && fixing < 0) try { await api('state'); problem(''); draw(); } catch {}
});

/* Pictures are shrunk here, sent to the local model, and then forgotten. */
async function bitmap(file) { try { return await createImageBitmap(file); } catch { throw new Error('cannot be opened. Save it as PNG or JPG.'); } }
function jpeg(bmp, w, h, ...from) {
  const c = el('canvas', {width: w, height: h}), g = c.getContext('2d');
  g.fillStyle = '#fff'; g.fillRect(0, 0, w, h); g.imageSmoothingQuality = 'high'; g.drawImage(bmp, ...from, 0, 0, w, h);
  return c.toDataURL('image/jpeg', 0.92);
}
async function shrink(file) {
  const b = await bitmap(file);
  if (b.height / b.width > 3.2) throw new Error('is a long scrolling screenshot. Crop it into normal screens first.');
  const k = Math.min(1, Math.sqrt(2.1e6 / (b.width * b.height)), 2200 / Math.max(b.width, b.height));
  return jpeg(b, Math.round(b.width * k), Math.round(b.height * k)).split(',')[1];
}
function drawQueue() {
  $('queue').replaceChildren(...queue.filter(q => q.state !== 'done').map(q => el('div', {className: q.state === 'bad' ? 'bad' : '',
    textContent: q.state === 'now' ? `Reading ${q.file.name} (${Math.round((Date.now() - q.since) / 1000)} s)` : q.state === 'bad' ? `${q.file.name}: ${q.why}` : `${q.file.name} is waiting`})));
}
async function add(files) {
  files = [...files];
  for (const f of files.filter(f => /\.json$/i.test(f.name))) await readExport(f);
  for (const f of files.filter(f => !/\.json$/i.test(f.name)).sort((a, b) => a.name.localeCompare(b.name, undefined, {numeric: true}))) queue.push({file: f, state: 'next'});
  drawQueue();
  if (reading) return;
  reading = true;
  const tick = setInterval(drawQueue, 1000);
  for (let q; q = queue.find(x => x.state === 'next');) {
    q.state = 'now'; q.since = Date.now(); drawQueue();
    try { await api('shot', {name: q.file.name, image: await shrink(q.file)}); q.state = 'done'; }
    catch (e) { q.state = 'bad'; q.why = e.message; }
    drawQueue(); if (fixing < 0) draw();
  }
  clearInterval(tick); reading = false;
}

/* TikTok's data export: every list called "Chat History with NAME:" is one chat. */
async function readExport(file) {
  let data; found = [];
  try { data = JSON.parse(await file.text()); } catch { problem(`${file.name} is not a readable JSON file.`); return; }
  (function walk(node) {
    if (!node || typeof node !== 'object') return;
    for (const [key, value] of Object.entries(node)) {
      const m = /^chat ?history with (.+?):?$/i.exec(key.trim());
      if (m && Array.isArray(value)) { const list = value.filter(x => x && x.From && typeof x.Content === 'string'); if (list.length) found.push({name: m[1].trim(), list}); }
      else walk(value);
    }
  })(data);
  if (!found.length) { problem(`No chats found in ${file.name}. When you request the export, choose JSON and include direct messages.`); return; }
  found.sort((a, b) => b.list.length - a.list.length);
  $('which').replaceChildren(...found.map((c, i) => el('option', {value: i, textContent: `${c.name} (${c.list.length} messages)`, selected: S.username && c.name.toLowerCase() === S.username.toLowerCase()})));
  $('chats').hidden = false;
}
$('take').onclick = async () => {
  const c = found[$('which').value]; if (!c) return;
  const at = d => { const t = Date.parse(String(d).trim().replace(' ', 'T').replace(/ ?UTC$/, '') + 'Z'); return Number.isNaN(t) ? null : t / 1000; };
  if (await run('import', {name: c.name, messages: c.list.map(m => ({friend: m.From.trim().toLowerCase() === c.name.toLowerCase(), text: m.Content, at: at(m.Date)}))})) { $('chats').hidden = true; found = []; }
};

$('files').onchange = e => { add(e.target.files); e.target.value = ''; };
for (const ev of ['dragenter', 'dragover']) addEventListener(ev, e => { e.preventDefault(); $('drop').classList.add('over'); });
for (const ev of ['dragleave', 'drop']) addEventListener(ev, e => { e.preventDefault(); $('drop').classList.remove('over'); });
addEventListener('drop', e => { if (e.dataTransfer.files.length) add(e.dataTransfer.files); });
addEventListener('paste', e => { if (e.clipboardData.files.length) add(e.clipboardData.files); });
$('pic').onchange = async e => {
  const f = e.target.files[0]; e.target.value = ''; if (!f) return;
  try { const b = await bitmap(f), s = Math.min(b.width, b.height); run('settings', {pfp: jpeg(b, 256, 256, (b.width - s) / 2, (b.height - s) / 2, s, s)}); }
  catch (err) { problem(`${f.name} ${err.message}`); }
};
$('picpick').onclick = () => $('pic').click();
$('picgone').onclick = () => run('settings', {pfp: ''});
for (const key of ['friend', 'username', 'reader', 'talker', 'voice', 'rate', 'own']) $(key).onchange = e => run('settings', {[key]: e.target.value});
$('phone').onchange = e => run('settings', {phone: e.target.checked});
$('theme').onclick = () => run('settings', {theme: S.theme === 'dark' ? 'light' : 'dark'});
$('panel').onclick = $('close').onclick = () => { document.body.classList.toggle('closed'); drawPanel(); };
$('top').onclick = () => { document.body.classList.remove('closed'); drawPanel(); $('work').scrollTop = 0; $('friend').focus(); };
$('learn').onclick = async () => { learning = true; draw(); let bad = ''; try { problem(''); await api('learn', {}); } catch (e) { bad = e.message; } learning = false; draw(); if (bad) problem(bad); };
$('addlinks').onclick = async () => { if (await run('links', {text: $('links').value})) $('links').value = ''; };
$('titles').onclick = async () => {
  asking = true; draw(); const start = S.videos.filter(v => !v.title).length;
  try { problem(''); do await api('titles', {}); while ((draw(), S.videos.some(v => !v.title && !v.asked))); await api('titles', {}); } catch (e) { problem(e.message); }
  asking = false; draw(); const left = S.videos.filter(v => !v.title).length;
  $('titlesnote').textContent = left === start ? 'TikTok gave no titles. Add a few words after each link instead: paste the link again with a note.' : `Got ${start - left} of ${start} titles.` + (left ? ' The rest may be deleted or private.' : '');
};
$('clear').onclick = () => { fixing = -1; run('chat/clear', {}); };
$('wipe').onclick = () => { $('wipeask').hidden = false; $('wipeno').focus(); };
$('wipeno').onclick = () => { $('wipeask').hidden = true; };
$('wipeyes').onclick = () => { $('wipeask').hidden = true; queue.length = 0; drawQueue(); run('wipe', {}); };
const send = () => { const t = $('text').value.trim(); if (!t || waiting || $('go').disabled) return; $('text').value = ''; $('text').style.height = ''; talk({text: t}); };
document.querySelector('#send form').onsubmit = e => { e.preventDefault(); send(); };
$('text').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } };
$('text').oninput = e => { e.target.style.height = 'auto'; e.target.style.height = e.target.scrollHeight + 'px'; };
run('state').then(() => { if (S && S.chat.length && innerWidth <= 820) { document.body.classList.add('closed'); drawPanel(); } });
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------
# Web server, reachable from this computer only unless started with --phone
# --------------------------------------------------------------------------

def phone_links(folder, port):
    """Links for the phone. The key in them stays the same, so a saved icon keeps working."""
    file = Path(folder) / "phone_key.txt"
    key = file.read_text("utf-8").strip() if file.exists() else ""
    if len(key) < 12:
        key = "".join(secrets.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(14))
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(key, "utf-8")
    hosts = [socket.gethostname()] if socket.gethostname().endswith(".local") else []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))     # sends nothing, only shows the Wi-Fi address
            hosts.append(probe.getsockname()[0])
        except OSError:
            pass
    return key, ["http://%s:%d/?key=%s" % (h, port, key) for h in hosts]


def make_handler(app, port, key="", links=()):
    routes = {"/api/settings": app.settings, "/api/shot": app.read_shot, "/api/shot/edit": app.edit_message,
              "/api/shot/drop": app.drop_shot, "/api/import": app.import_chat, "/api/learn": app.learn,
              "/api/links": app.add_links, "/api/links/drop": app.drop_link, "/api/titles": app.titles,
              "/api/chat": app.say, "/api/unprompted": app.unprompted, "/api/chat/fix": app.fix,
              "/api/chat/clear": app.clear, "/api/wipe": app.wipe}
    hosts = {"127.0.0.1:%d" % port, "localhost:%d" % port}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def allowed(self):
            """This computer always; a phone only with the key from its link."""
            if self.client_address[0] == "127.0.0.1":
                return self.headers.get("Host") in hosts
            given = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get("key", [""])[0]
            cookie = re.search(r"friendbot_key=(\w+)", self.headers.get("Cookie") or "")
            return bool(key) and any(hmac.compare_digest(x.encode(), key.encode())
                                     for x in (given, cookie.group(1) if cookie else ""))

        def reply(self, code, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.head(code, kind, len(data))
            self.send(data)

        def send(self, data):
            try:
                self.wfile.write(data)
                self.wfile.flush()
                return True
            except OSError:
                return False                    # the page was closed while waiting

        def head(self, code, kind, size=None):
            try:
                self.send_response(code)
                if key and code == 200 and self.client_address[0] != "127.0.0.1":
                    self.send_header("Set-Cookie", "friendbot_key=%s; Path=/; Max-Age=31536000; HttpOnly; SameSite=Strict" % key)
                self.send_header("Content-Type", kind if kind.startswith("image/") else kind + "; charset=utf-8")
                self.send_header("X-Content-Type-Options", "nosniff")
                if size is not None:
                    self.send_header("Content-Length", str(size))
                self.send_header("Cache-Control", "no-store")
                # The page itself cannot load from or send to anywhere else.
                self.send_header("Content-Security-Policy",
                                 "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                 "img-src 'self' data: blob:; connect-src 'self'; form-action 'none'; frame-ancestors 'none'")
                self.end_headers()
            except OSError:
                pass

        def state(self):
            here = self.client_address[0] == "127.0.0.1"
            return dict(app.view(), folder=str(app.store.folder.resolve()), links=list(links) if here else [])

        def work(self, action, body):
            """Run one action. Blanks keep slow answers from timing out in the browser."""
            box = {}

            def job():
                try:
                    action(body)
                    box["out"] = self.state()
                except Problem as e:
                    box["out"] = {"error": str(e)}
                except Exception as e:          # show it instead of hanging the page
                    print("Error:", repr(e), file=sys.stderr)
                    box["out"] = {"error": "Something went wrong: %s" % e}

            thread = threading.Thread(target=job)
            thread.start()
            self.head(200, "application/json")
            thread.join(PULSE)
            while thread.is_alive():
                if not self.send(b" "):
                    return                      # the job still finishes and is saved
                thread.join(PULSE)
            self.send(json.dumps(box["out"], ensure_ascii=False).encode("utf-8"))

        def do_GET(self):
            if not self.allowed():
                return self.reply(403, b"<!DOCTYPE html><meta name=viewport content='width=device-width'><p>Open the full link "
                                       b"that friendbot shows on your computer, including the part after ?key=", "text/html")
            if urllib.parse.urlsplit(self.path).path == "/":
                return self.reply(200, PAGE.encode("utf-8"), "text/html")
            if self.path == "/api/state":
                return self.reply(200, self.state())
            if self.path.startswith("/cover/"):
                cover = app.store.covers / re.sub(r"\W", "_", urllib.parse.unquote(self.path[7:]))
                if cover.is_file():
                    return self.reply(200, cover.read_bytes(), "image/jpeg")
            self.reply(404, {"error": "Not found."})

        def do_POST(self):
            # The extra header keeps other websites from calling this server.
            if not self.allowed() or self.headers.get("X-Friendbot") != "1":
                return self.reply(403, {"error": "Not allowed. Open the full link that friendbot shows on your computer."})
            action = routes.get(self.path)
            size = int(self.headers.get("Content-Length") or 0)
            if not action or size > MAX_BODY:
                return self.reply(404, {"error": "Not found, or the file is too big."})
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
            except ValueError:
                body = {}
            self.work(action, body if isinstance(body, dict) else {})

    return Handler


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Chat with a local AI imitation of how a friend texts.")
    p.add_argument("--data", default=str(here / "friendbot_data"))
    p.add_argument("--phone", action="store_true")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--ollama-port", type=int, default=11434)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()

    app = App(Store(a.data), Ollama(a.ollama_port))
    key, links = phone_links(a.data, a.port) if a.phone else ("", [])
    ThreadingHTTPServer.allow_reuse_address = os.name != "nt"   # Windows would start a second copy
    try:
        server = ThreadingHTTPServer(("0.0.0.0" if a.phone else "127.0.0.1", a.port), make_handler(app, a.port, key, links))
    except OSError:
        sys.exit("Port %d is in use. friendbot may already be running; otherwise try --port %d." % (a.port, a.port + 1))
    server.daemon_threads = True
    url = "http://127.0.0.1:%d" % a.port
    print("friendbot is running at %s\nClose this window or press Ctrl+C to stop it." % url)
    if links:
        print("\nOn your phone, in the same Wi-Fi, open:\n  " + "\n  or  ".join(links))
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
