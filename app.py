from flask import Flask, render_template, Response, request, jsonify
from flask_socketio import SocketIO
import pickle
import cv2
import mediapipe as mp
import numpy as np
import warnings
import threading
import time
import os

warnings.filterwarnings("ignore")

# ── NLTK ──────────────────────────────────────────────────────────────────────
try:
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    NLTK_READY = True
except ImportError:
    NLTK_READY = False

# ── deep_translator ───────────────────────────────────────────────────────────
try:
    from deep_translator import GoogleTranslator
    TRANSLATOR_READY = True
except ImportError:
    TRANSLATOR_READY = False

# ─────────────────────────────────────────────────────────────────────────────
# Flask + SocketIO
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# ─────────────────────────────────────────────────────────────────────────────
# PATHS — all absolute so they work regardless of where you run from
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, 'static')
MP4_DIR    = STATIC_DIR                              # A.mp4, B.mp4 etc. live directly in static/
GIF_DIR    = os.path.join(STATIC_DIR, 'ISL_Gif')    # 80+ phrase GIFs
LETTER_DIR = os.path.join(STATIC_DIR, 'letters')    # a-z fallback JPGs


def static_exists(rel_path):
    """Return True if static/rel_path exists on disk."""
    return os.path.isfile(os.path.join(STATIC_DIR, rel_path))


def startup_diagnostic():
    print("\n" + "="*60)
    print("ASSET DIAGNOSTIC")
    print(f"  BASE_DIR   : {BASE_DIR}")
    print(f"  STATIC_DIR : {STATIC_DIR}")
    print(f"  MP4_DIR    : {MP4_DIR}")
    print("="*60)
    expected = [
        'A','B','C','D','E','F','G','H','I','J','K','L','M',
        'N','O','P','Q','R','S','T','U','V','W','X','Y','Z','Hello'
    ]
    print("\nMP4 files check (looking in static/ directly):")
    for name in expected:
        path = os.path.join(MP4_DIR, f"{name}.mp4")
        print(f"  {'OK    ' if os.path.isfile(path) else 'MISSING'}  {name}.mp4")
    print(f"\nISL_Gif/ exists : {os.path.isdir(GIF_DIR)}")
    print(f"letters/  exists : {os.path.isdir(LETTER_DIR)}")
    print("="*60 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────────────────────────
model_path = os.path.join(BASE_DIR, 'model.p')
try:
    model_dict = pickle.load(open(model_path, 'rb'))
    model = model_dict['model']
    print("✅ Model loaded successfully")
except Exception as e:
    print("❌ Error loading model:", e)
    model = None

# ─────────────────────────────────────────────────────────────────────────────
# Labels — 33 classes
# ─────────────────────────────────────────────────────────────────────────────
labels_dict = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H',
    8: 'I', 9: 'J', 10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P',
    16: 'Q', 17: 'R', 18: 'S', 19: 'T', 20: 'U', 21: 'V', 22: 'W',
    23: 'X', 24: 'Y', 25: 'Z', 26: 'Hello', 27: 'Done', 28: 'Thank You',
    29: 'I Love You', 30: 'Sorry', 31: 'Please', 32: 'You Are Welcome'
}

# ─────────────────────────────────────────────────────────────────────────────
# ASSET MAP
# For each label: mp4 path (relative to static/) > gif > spell fallback
# ─────────────────────────────────────────────────────────────────────────────
ASSET_MAP = {
    'A': {'mp4': 'A.mp4'}, 'B': {'mp4': 'B.mp4'}, 'C': {'mp4': 'C.mp4'},
    'D': {'mp4': 'D.mp4'}, 'E': {'mp4': 'E.mp4'}, 'F': {'mp4': 'F.mp4'},
    'G': {'mp4': 'G.mp4'}, 'H': {'mp4': 'H.mp4'}, 'I': {'mp4': 'I.mp4'},
    'J': {'mp4': 'J.mp4'}, 'K': {'mp4': 'K.mp4'}, 'L': {'mp4': 'L.mp4'},
    'M': {'mp4': 'M.mp4'}, 'N': {'mp4': 'N.mp4'}, 'O': {'mp4': 'O.mp4'},
    'P': {'mp4': 'P.mp4'}, 'Q': {'mp4': 'Q.mp4'}, 'R': {'mp4': 'R.mp4'},
    'S': {'mp4': 'S.mp4'}, 'T': {'mp4': 'T.mp4'}, 'U': {'mp4': 'U.mp4'},
    'V': {'mp4': 'V.mp4'}, 'W': {'mp4': 'W.mp4'}, 'X': {'mp4': 'X.mp4'},
    'Y': {'mp4': 'Y.mp4'}, 'Z': {'mp4': 'Z.mp4'},
    'Hello':           {'mp4': 'Hello.mp4',      'gif': 'ISL_Gif/hello.gif'},
    'Done':            {'mp4': 'Done.mp4',        'spell': ['D','O','N','E']},
    'Thank You':       {'mp4': 'Thank You.mp4',   'spell': ['T','H','A','N','K','Y','O','U']},
    'I Love You':      {'mp4': 'I Love You.mp4',  'spell': ['I','L','O','V','E','Y','O','U']},
    'Sorry':           {'mp4': 'Sorry.mp4',       'gif': 'ISL_Gif/i am sorry.gif'},
    'Please':          {'mp4': 'Please.mp4',      'spell': ['P','L','E','A','S','E']},
    'You Are Welcome': {'mp4': 'You Are Welcome.mp4', 'spell': ['W','E','L','C','O','M','E']},
}


def resolve_label_asset(label):
    """
    Resolve a model label → best available asset.
    Priority: mp4 > gif > spell (recursive) > none
    All paths are relative to static/ so Flask can serve them as /static/...
    """
    entry = ASSET_MAP.get(label)
    if not entry:
        return [{'type': 'none', 'src': '', 'label': label}]

    # 1. mp4
    mp4_rel = entry.get('mp4', '')
    if mp4_rel and static_exists(mp4_rel):
        return [{'type': 'mp4', 'src': f'/static/{mp4_rel}', 'label': label}]

    # 2. gif
    gif_rel = entry.get('gif', '')
    if gif_rel and static_exists(gif_rel):
        return [{'type': 'gif', 'src': f'/static/{gif_rel}', 'label': label}]

    # 3. spell out letter by letter
    spell = entry.get('spell', [])
    if spell:
        assets = []
        for ch in spell:
            assets.extend(resolve_label_asset(ch))
        return assets

    return [{'type': 'none', 'src': '', 'label': f'{label} (asset pending)'}]


# ─────────────────────────────────────────────────────────────────────────────
# MediaPipe — MUST init in main thread before Flask starts
# ─────────────────────────────────────────────────────────────────────────────
print("⏳ Loading MediaPipe...")
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands      = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
print("✅ MediaPipe ready")

# ─────────────────────────────────────────────────────────────────────────────
# Shared frame storage (camera thread writes, generate_frames reads)
# ─────────────────────────────────────────────────────────────────────────────
output_frame = None
frame_lock   = threading.Lock()


def camera_thread():
    global output_frame
    print("📷 Camera thread starting...")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS,          30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    if not cap.isOpened():
        print("❌ Could not open camera")
        return
    print("✅ Camera opened — streaming frames")

    while True:
        success, frame = cap.read()
        if not success or frame is None:
            time.sleep(0.05)
            continue

        frame  = cv2.flip(frame, 1)
        H, W, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results   = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                data_aux, x_, y_ = [], [], []
                for lm in hand_landmarks.landmark:
                    x_.append(lm.x)
                    y_.append(lm.y)
                for lm in hand_landmarks.landmark:
                    data_aux.append(lm.x - min(x_))
                    data_aux.append(lm.y - min(y_))

                x1 = max(0, int(min(x_) * W) - 10)
                y1 = max(0, int(min(y_) * H) - 10)
                x2 = min(W, int(max(x_) * W) + 10)
                y2 = min(H, int(max(y_) * H) + 10)

                if model:
                    try:
                        prediction      = model.predict([np.asarray(data_aux)])
                        proba           = model.predict_proba([np.asarray(data_aux)])
                        predicted_label = labels_dict[int(prediction[0])]
                        confidence      = float(max(proba[0]))
                        assets          = resolve_label_asset(predicted_label)

                        socketio.emit('prediction', {
                            'text':       predicted_label,
                            'confidence': confidence,
                            'assets':     assets
                        })

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                        cv2.putText(frame,
                                    f"{predicted_label}  {confidence*100:.0f}%",
                                    (x1, max(y1 - 10, 20)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                                    (0, 200, 0), 2, cv2.LINE_AA)
                    except Exception as e:
                        print(f"⚠️ Prediction error: {e}")

        with frame_lock:
            output_frame = frame.copy()

    cap.release()


def generate_frames():
    """Picks up latest frame and streams as MJPEG."""
    while True:
        with frame_lock:
            if output_frame is None:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank, "Starting camera...", (160, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                frame = blank
            else:
                frame = output_frame.copy()

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n'
               + buffer.tobytes() + b'\r\n')
        time.sleep(0.033)


# ─────────────────────────────────────────────────────────────────────────────
# NLP — converts raw sentence into a word/letter list for sign lookup
# ─────────────────────────────────────────────────────────────────────────────
ZIP1_STOPWORDS = set([
    "mightn't",'re','wasn','wouldn','be','has','that','does','shouldn','do',
    "you've",'off','for',"didn't",'m','ain','haven',"weren't",'are',"she's",
    "wasn't",'its',"haven't","wouldn't",'don','weren','s',"you'd","don't",
    'doesn',"hadn't",'is','was',"that'll","should've",'a','then','the',
    'mustn','i','nor','as',"it's","needn't",'d','am','have','hasn','o',
    "aren't","you'll","couldn't","you're","mustn't",'didn',"doesn't",'ll',
    'an','hadn','whom','y',"hasn't",'itself','couldn','needn',"shan't",'isn',
    'been','such','shan',"shouldn't",'aren','being','were','did','ma','t',
    'having','mightn','ve',"isn't","won't"
])


def nlp_process(text):
    """Returns list of words/letters to look up signs for."""
    if not NLTK_READY:
        return [c.upper() for c in text.replace(' ', '')]

    lr     = WordNetLemmatizer()
    words  = word_tokenize(text)
    tagged = nltk.pos_tag(words)

    tense = {
        "future":             len([w for w, p in tagged if p == "MD"]),
        "present":            len([w for w, p in tagged if p in ("VBP","VBZ","VBG")]),
        "past":               len([w for w, p in tagged if p in ("VBD","VBN")]),
        "present_continuous": len([w for w, p in tagged if p == "VBG"]),
    }

    filtered = []
    for w, (_, p) in zip(words, tagged):
        if w.lower() not in ZIP1_STOPWORDS:
            if p in ('VBG','VBD','VBZ','VBN','NN'):
                filtered.append(lr.lemmatize(w, pos='v'))
            elif p in ('JJ','JJR','JJS','RBR','RBS'):
                filtered.append(lr.lemmatize(w, pos='a'))
            else:
                filtered.append(lr.lemmatize(w))

    words = ['Me' if w == 'I' else w for w in filtered]

    probable_tense = max(tense, key=tense.get)
    if probable_tense == "past" and tense["past"] >= 1:
        words = ["Before"] + words
    elif probable_tense == "future" and tense["future"] >= 1:
        if "Will" not in words:
            words = ["Will"] + words
    elif probable_tense == "present" and tense["present_continuous"] >= 1:
        words = ["Now"] + words

    # Spell out any word that doesn't have a whole-word mp4 in static/
    final = []
    for w in words:
        if static_exists(f'{w}.mp4') or w in ASSET_MAP:
            final.append(w)
        else:
            for c in w:
                if c.strip():
                    final.append(c.upper())
    return final


def resolve_text_assets(words):
    """
    Resolve a list of words/letters → asset dicts.
    Priority per word: ASSET_MAP > ISL_Gif phrase GIF > dynamic mp4 > none
    """
    # Build gif index once (filename without extension → filename)
    gif_index = {}
    if os.path.isdir(GIF_DIR):
        for f in os.listdir(GIF_DIR):
            if f.lower().endswith('.gif'):
                gif_index[os.path.splitext(f)[0].lower()] = f

    assets = []
    for word in words:
        w = word.strip()
        if not w:
            continue

        # 1. ASSET_MAP (A-Z + 7 phrases)
        map_key = w if w in ASSET_MAP else (w.upper() if w.upper() in ASSET_MAP else None)
        if map_key:
            assets.extend(resolve_label_asset(map_key))
            continue

        # 2. GIF phrase match (80+ ISL phrases)
        if w.lower() in gif_index:
            assets.append({'type': 'gif',
                           'src':  f'/static/ISL_Gif/{gif_index[w.lower()]}',
                           'label': w})
            continue

        # 3. Dynamic mp4 in static/
        if static_exists(f'{w}.mp4'):
            assets.append({'type': 'mp4',
                           'src':  f'/static/{w}.mp4',
                           'label': w})
            continue

        # 4. Nothing found
        assets.append({'type': 'none', 'src': '', 'label': w})

    return assets


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/process', methods=['POST'])
def process():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400
    text = data['text'].strip()
    if not text:
        return jsonify({'error': 'Empty text'}), 400

    # Build gif index for whole-phrase check
    gif_index = {}
    if os.path.isdir(GIF_DIR):
        for f in os.listdir(GIF_DIR):
            if f.lower().endswith('.gif'):
                gif_index[os.path.splitext(f)[0].lower()] = f

    # Whole-phrase GIF match first (e.g. "good morning")
    if text.lower() in gif_index:
        assets = [{'type': 'gif',
                   'src':  f'/static/ISL_Gif/{gif_index[text.lower()]}',
                   'label': text}]
        return jsonify({'words': [text], 'assets': assets})

    words  = nlp_process(text)
    assets = resolve_text_assets(words)
    return jsonify({'words': words, 'assets': assets})


@app.route('/translate', methods=['POST'])
def translate():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'Missing text'}), 400
    text = data['text'].strip()
    if not text:
        return jsonify({'translated_text': ''})
    if not TRANSLATOR_READY:
        return jsonify({'error': 'pip install deep-translator'}), 503
    try:
        translated = GoogleTranslator(source='auto', target='hi').translate(text)
        return jsonify({'translated_text': translated})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/debug')
def debug():
    """Visit /debug in browser to see full asset status."""
    expected = [
        'A','B','C','D','E','F','G','H','I','J','K','L','M',
        'N','O','P','Q','R','S','T','U','V','W','X','Y','Z','Hello'
    ]
    checks = []
    for name in expected:
        full  = os.path.join(STATIC_DIR, f"{name}.mp4")   # correct path now
        found = os.path.isfile(full)
        checks.append({'name': f'{name}.mp4', 'found': found, 'path': full})

    rows = ''.join(
        f"<tr style='color:{'#22c55e' if c['found'] else '#ef4444'}'>"
        f"<td style='padding:4px 12px'>{'✅' if c['found'] else '❌'}</td>"
        f"<td style='padding:4px 12px'>{c['name']}</td>"
        f"<td style='padding:4px 12px;font-size:0.8rem;color:#94a3b8'>{c['path']}</td>"
        f"</tr>"
        for c in checks
    )

    mp4_files    = sorted(f for f in os.listdir(STATIC_DIR) if f.endswith('.mp4')) if os.path.isdir(STATIC_DIR) else []
    gif_files    = sorted(os.listdir(GIF_DIR))    if os.path.isdir(GIF_DIR)    else []
    letter_files = sorted(os.listdir(LETTER_DIR)) if os.path.isdir(LETTER_DIR) else []

    return f"""<!DOCTYPE html>
<html><head><title>Sign2Text Debug</title>
<style>
body{{background:#0d0f14;color:#e2e8f0;font-family:monospace;padding:30px}}
h2{{color:#60a5fa;margin-bottom:20px}}
table{{border-collapse:collapse;width:100%}}
td{{border-bottom:1px solid #1e2333;vertical-align:top}}
.box{{background:#161a24;border-radius:8px;padding:16px;margin-bottom:20px}}
</style></head><body>
<h2>Sign2Text — Asset Debug</h2>
<div class='box'>
  <b>BASE_DIR:</b> {BASE_DIR}<br>
  <b>STATIC_DIR:</b> {STATIC_DIR}<br>
  <b>MP4s live in:</b> {MP4_DIR}<br>
  <b>ISL_Gif/ exists:</b> {os.path.isdir(GIF_DIR)}<br>
  <b>letters/ exists:</b> {os.path.isdir(LETTER_DIR)}
</div>
<div class='box'>
  <b>MP4 files found in static/:</b><br>
  <span style='color:#94a3b8'>{mp4_files if mp4_files else '(none)'}</span>
</div>
<div class='box'>
<table>
<tr><th style='text-align:left;padding:4px 12px'>Status</th>
    <th style='text-align:left;padding:4px 12px'>File</th>
    <th style='text-align:left;padding:4px 12px'>Full path checked</th></tr>
{rows}
</table>
</div>
<div class='box'>
  <b>ISL_Gif/ files ({len(gif_files)}):</b><br>
  <span style='color:#94a3b8;font-size:0.8rem'>{', '.join(gif_files[:30])}{'…' if len(gif_files)>30 else ''}</span>
</div>
<div class='box'>
  <b>letters/ files ({len(letter_files)}):</b><br>
  <span style='color:#94a3b8;font-size:0.8rem'>{', '.join(letter_files)}</span>
</div>
</body></html>"""


# ─────────────────────────────────────────────────────────────────────────────
# SocketIO events
# ─────────────────────────────────────────────────────────────────────────────
@socketio.on('connect')
def handle_connect():
    print("✅ Client connected")

@socketio.on('disconnect')
def handle_disconnect():
    print("🔌 Client disconnected")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    startup_diagnostic()
    t = threading.Thread(target=camera_thread, daemon=True)
    t.start()
    print("🚀 Sign2Text running at http://127.0.0.1:5000/")
    print("🔍 Debug page  : http://127.0.0.1:5000/debug")
    socketio.run(app, host='127.0.0.1', port=5000, debug=False)