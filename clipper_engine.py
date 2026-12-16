import os, re, json, math, subprocess, urllib.request
import cv2
from faster_whisper import WhisperModel
from google import genai

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
target_url = os.environ["VIDEO_URL"].strip()

def extract_yt_id(url):
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([a-zA-Z0-9_-]{11})", url)
    return m.group(1) if m else None

def download_zero_cookies(url, out_path="source.mp4"):
    # Layer 1: Cobalt Public API Instances (Zero-Cookie YouTube Downloader)
    cobalt_hosts = ["api.cobalt.tools", "https://kwiatekmiki.com", "cobalt.timelessnesses.me", "co.wuk.sh"]
    for chost in cobalt_hosts:
        try:
            payload = json.dumps({"url": url, "videoQuality": "720", "filenameStyle": "basic"}).encode("utf-8")
            req = urllib.request.Request(
                f"https://{chost}/",
                data=payload,
                headers={"Accept": "application/json", "Content-Type": "application/json", "User-Agent": "Mozilla/5.0"}
            )
            res = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8"))
            dl_url = res.get("url")
            if dl_url:
                subprocess.run(["curl", "-L", "-s", dl_url, "-o", out_path], check=True)
                if os.path.exists(out_path) and os.path.getsize(out_path) > 1_500_000:
                    print(f"Downloaded successfully via Cobalt ({chost})!")
                    return
        except Exception:
            continue

    # Layer 2: Piped & Invidious Public Mirrors
    yt_id = extract_yt_id(url)
    if yt_id:
        for host in ["pipedapi.adminforge.de", "api.piped.private.coffee", "pipedapi.kavin.rocks", "api.piped.yt"]:
            try:
                req = urllib.request.Request(f"https://{host}/streams/{yt_id}", headers={"User-Agent": "Mozilla/5.0"})
                data = json.loads(urllib.request.urlopen(req, timeout=12).read().decode("utf-8"))
                mp4s = [s for s in data.get("videoStreams", []) if s.get("format") == "MPEG_4" and not s.get("videoOnly")]
                if mp4s:
                    best = sorted(mp4s, key=lambda x: int(re.sub(r"\D", "", x.get("quality", "0")) or 0), reverse=True)[0]
                    subprocess.run(["curl", "-L", "-s", best["url"], "-o", out_path], check=True)
                    if os.path.exists(out_path) and os.path.getsize(out_path) > 1_500_000:
                        return
            except Exception:
                continue

        for ihost in ["inv.nadeko.net", "invidious.nerdvpn.de", "invidious.f5.si", "yt.artemislena.eu"]:
            try:
                req = urllib.request.Request(f"https://{ihost}/api/v1/videos/{yt_id}", headers={"User-Agent": "Mozilla/5.0"})
                data = json.loads(urllib.request.urlopen(req, timeout=12).read().decode("utf-8"))
                mp4s = [f for f in data.get("formatStreams", []) if "mp4" in f.get("container", "")]
                if mp4s:
                    subprocess.run(["curl", "-L", "-s", mp4s[-1]["url"], "-o", out_path], check=True)
                    if os.path.exists(out_path) and os.path.getsize(out_path) > 1_500_000:
                        return
            except Exception:
                continue

    # Layer 3: yt-dlp with Deno JS runtime (Twitch, Kick, Drive, and unblocked links)
    for client_type in ["tv_embedded,mweb", "default"]:
        try:
            cmd = ["yt-dlp", "-f", "best[height<=1080][ext=mp4]/best[ext=mp4]/best", "-o", out_path]
            if client_type != "default":
                cmd.extend(["--extractor-args", f"youtube:player_client={client_type}"])
            cmd.append(url)
            subprocess.run(cmd, check=True)
            if os.path.exists(out_path) and os.path.getsize(out_path) > 1_500_000:
                return
        except Exception:
            continue

    raise RuntimeError("YouTube blocked server IP. Tip: Download the video via cnvmp3/cobalt, upload to Google Drive/Catbox, and paste that link!")

def get_loudness(src, start_t, dur_t):
    try:
        cmd = ["ffmpeg", "-ss", str(start_t), "-t", str(min(dur_t, 45)), "-i", src, "-af", "volumedetect", "-f", "null", "-"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        m = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", res.stderr)
        p = re.search(r"max_volume:\s*([-\d.]+)\s*dB", res.stderr)
        mean_db = float(m.group(1)) if m else -30.0
        max_db = float(p.group(1)) if p else -10.0
        return round((mean_db + 40) * 1.5 + (max_db + 20) * 2.0, 2)
    except Exception:
        return 0.0

def fmt_ass_time(sec):
    h_t = int(sec // 3600)
    m_t = int((sec % 3600) // 60)
    s_t = int(sec % 60)
    cs = min(99, int(round((sec - int(sec)) * 100)))
    return f"{h_t}:{m_t:02d}:{s_t:02d}.{cs:02d}"

os.makedirs("output_clips", exist_ok=True)
print("1. Downloading video (Zero Cookies + Cobalt/Deno):", target_url)
download_zero_cookies(target_url, "source.mp4")

print("2. Transcribing with Whisper Small AI...")
subprocess.run(["ffmpeg", "-y", "-i", "source.mp4", "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "audio.wav"], check=True)
model = WhisperModel("small", device="cpu", compute_type="int8")
segs_gen, _ = model.transcribe("audio.wav", word_timestamps=True)

words_data, segments = [], []
for seg in segs_gen:
    segments.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip()})
    if seg.words:
        for w in seg.words:
            words_data.append({"start": round(w.start, 2), "end": round(w.end, 2), "word": w.word.strip()})
print("3. Measuring audio dB peaks & selecting Top 3 Viral Clips with Gemini...")
windows = []
for i in range(0, len(segments), 6):
    chunk = segments[i:i+16]
    if not chunk:
        continue
    w_start, w_end = chunk[0]["start"], chunk[-1]["end"]
    dur = w_end - w_start
    if dur < 25 or dur > 58:
        continue
    full_text = " ".join(s["text"] for s in chunk)
    wps = len(full_text.split()) / max(dur, 1.0)
    text_energy = wps * 8 + (full_text.count("!") + full_text.count("?")) * 2.5
    windows.append({"start": w_start, "end": w_end, "text_energy": round(text_energy, 2), "text": full_text})

pre_top = sorted(windows, key=lambda x: x["text_energy"], reverse=True)[:15]
for w in pre_top:
    w["total_energy"] = round(w["text_energy"] + get_loudness("source.mp4", w["start"], w["end"] - w["start"]), 2)

top_loud = sorted(pre_top, key=lambda x: x["total_energy"], reverse=True)[:8]
prompt = f"""You are a 10M+ subscriber viral Shorts director.
From these highest-energy moments, select the TOP 3 viral Shorts (30 to 50 seconds each).
Moments: {json.dumps(top_loud, indent=2)}
Return ONLY a valid JSON array of 3 objects:
[
  {{"title": "Viral Title #shorts", "top_hook": "4-5 WORD HOOK", "description": "Description #shorts #viral", "start": 10.0, "end": 45.0}}
]"""
res = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
clips = json.loads(res.text.replace("```json", "").replace("```", "").strip())[:3]

subprocess.run([
    "ffmpeg", "-y", "-f", "lavfi", "-i", "anoisesrc=d=0.65:c=pink:r=44100:a=0.40",
    "-f", "lavfi", "-i", "sine=f=52:d=0.65:r=44100",
    "-filter_complex", "[0:a]bandpass=f=900:w=550,afade=t=in:st=0:d=0.22,afade=t=out:st=0.28:d=0.37[w];[1:a]afade=t=in:st=0.14:d=0.07,afade=t=out:st=0.22:d=0.43,volume=0.65[b];[w][b]amix=inputs=2:duration=longest[sfx]",
    "-map", "[sfx]", "whoosh.wav"
], check=True)

summary = []
for idx, meta in enumerate(clips, start=1):
    print(f"4. Rendering PRO MAX Short #{idx}/3...")
    start_sec, end_sec = float(meta["start"]), float(meta["end"])
    duration = max(15.0, min(58.0, end_sec - start_sec))
    seg_f, crop_f, ass_f = f"seg_{idx}.mp4", f"crop_{idx}.mp4", f"subs_{idx}.ass"
    out_f = f"output_clips/Viral_Short_{idx}.mp4"

    subprocess.run(["ffmpeg", "-y", "-ss", str(start_sec), "-i", "source.mp4", "-t", str(duration), "-c:v", "libx264", "-crf", "17", "-c:a", "aac", seg_f], check=True)
    cap = cv2.VideoCapture(seg_f)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    target_w = min(w, int(h * 9 / 16))
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") if hasattr(cv2, "CascadeClassifier") else None
    out = cv2.VideoWriter(crop_f, cv2.VideoWriter_fourcc(*"mp4v"), fps, (1080, 1920))

    cx = tcx = float(w // 2)
    f_i = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        if face_cascade is not None and f_i % 8 == 0:
            faces = face_cascade.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.2, 5, minSize=(60, 60))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                tcx = float(fx + fw // 2)
        cx = cx * 0.90 + tcx * 0.10
        t_now = f_i / fps
        zoom = 1.09 if 3.0 <= (t_now % 7.0) <= 4.2 else (1.0 + 0.03 * math.sin(t_now * 1.2))
        zw, zh = int(target_w / zoom), int(h / zoom)
        x1, y1 = max(0, min(w - zw, int(cx) - zw // 2)), max(0, (h - zh) // 2)
        res_f = cv2.resize(frame[y1:y1+zh, x1:x1+zw], (1080, 1920), interpolation=cv2.INTER_LANCZOS4)
        hsv = cv2.cvtColor(res_f, cv2.COLOR_BGR2HSV).astype("float32")
        hsv[:, :, 1] = cv2.min(hsv[:, :, 1] * 1.12, 255)
        hsv[:, :, 2] = cv2.min(hsv[:, :, 2] * 1.04, 255)
        out.write(cv2.cvtColor(hsv.astype("uint8"), cv2.COLOR_HSV2BGR))
        f_i += 1
    cap.release()
    out.release()

    top_hook = re.sub(r"[^A-Z0-9 ?!.-]", "", str(meta.get("top_hook", "")).upper()).strip()
    events = [f"Dialogue: 1,0:00:00.00,{fmt_ass_time(duration)},TopBanner,,0,0,0,,{{\\fscx120\\fscy120\\t(0,200,\\fscx100\\fscy100)}}{top_hook}"] if top_hook else []
    colors = ["{\\c&H00E5FF&}", "{\\c&HFFFFFF&}", "{\\c&H45FF45&}"]
    c_words = [w for w in words_data if w["start"] >= start_sec and w["end"] <= start_sec + duration]
    for i, wi in enumerate(c_words):
        t0, t1 = max(0.0, wi["start"] - start_sec), min(duration, wi["end"] - start_sec + 0.06)
        if t1 <= t0: t1 = min(duration, t0 + 0.14)
        txt = re.sub(r"[^A-Z0-9 ?!.-]", "", wi["word"].upper()).strip()
        if txt:
            tilt = "\\frz3" if i % 4 == 1 else ("\\frz-3" if i % 4 == 3 else "\\frz0")
            events.append(f"Dialogue: 0,{fmt_ass_time(t0)},{fmt_ass_time(t1)},CapStyle,,0,0,0,,{{\\fscx130\\fscy130{tilt}\\t(0,85,\\fscx100\\fscy100\\frz0)}}{colors[i%3]}{txt}")

    ass_head = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: CapStyle,DejaVu Sans,102,&H00FFFFFF,&H0000FFFF,&H00000000,&HC0000000,-1,0,0,0,100,100,2,0,1,10,5,2,40,40,430,1
Style: TopBanner,DejaVu Sans,58,&H00FFFFFF,&H00FFFFFF,&H000F0FE8,&H000F0FE8,-1,0,0,0,100,100,1,0,3,24,0,8,50,50,165,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    with open(ass_f, "w", encoding="utf-8") as f:
        f.write(ass_head + "\n".join(events) + "\n")

    subprocess.run([
        "ffmpeg", "-y", "-i", crop_f, "-i", seg_f, "-i", "whoosh.wav",
        "-filter_complex", "[2:a]adelay=0|0[s1];[2:a]adelay=3000|3000,volume=0.70[s2];[1:a]loudnorm=I=-14:TP=-1.5:LRA=11[v];[v][s1][s2]amix=inputs=3:duration=first:normalize=0[a]",
        "-map", "0:v:0", "-map", "[a]", "-vf", f"ass={ass_f}",
        "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", out_f
    ], check=True)
    summary.append(f"=== CLIP #{idx} ===\nTitle: {meta['title']}\nHook: {meta['top_hook']}\nDescription: {meta['description']}\n")

with open("output_clips/Titles_And_Descriptions.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(summary))
print("DONE! All 3 PRO MAX Viral Shorts ready for download!")
