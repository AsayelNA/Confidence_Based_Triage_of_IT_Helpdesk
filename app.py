
Asayil N. Alghamdi

Asayil N. Alghamdi
import base64
import html as H
import re
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# ================= Project info =================
INFO = {
    "university": "Effat University",
    "location": "Jeddah, Saudi Arabia",
    "department": "Department of Electrical and Computer Engineering",
    "program": "Artificial Intelligence Engineering",
    "course": "MEAI 501",
    "course_title": "Intelligent Systems Design",
    "instructor": "Dr. Malak Abdullah",
    "students": [("Asayel Alghamdi", "G26101850"), ("Eman Swaid", "G26101901")],
}
NAVY, NAVY2, GOLD, GOLD2 = "#0B2A4A", "#17406B", "#C9A24B", "#E2C77F"
SELF, STAFF, BAD, MUT = "#2E8B57", "#D9822B", "#C0392B", "#5B6B80"
LOGO = Path(__file__).with_name("effat-logo.png")

st.set_page_config(page_title="Confidence-Based Triage — Effat University",
                   page_icon="🎫", layout="wide")

st.markdown("""<style>
.stApp{background:#F5F7FA}
.block-container{padding-top:1.2rem;max-width:1100px}
.top{background:#fff;text-align:center;padding:16px 20px 10px;border:1px solid #DCE2EA;border-radius:14px 14px 0 0}
.top img{height:110px}
.wm{color:#0B2A4A}.wm .ar{font-size:1.8rem;font-weight:700}.wm .en{letter-spacing:.14em;font-weight:700;font-size:.95rem}
.dept{color:#0B2A4A;font-size:.92rem;margin-top:8px;font-weight:600}.dept .sep{color:#C9A24B;margin:0 6px}
.hdr{background:linear-gradient(135deg,#0B2A4A,#17406B);color:#fff;padding:22px 20px;border-radius:0 0 14px 14px;border-bottom:5px solid #C9A24B;text-align:center;margin-bottom:10px}
.hdr h1{color:#fff !important;margin:0 0 2px;font-size:1.7rem;padding:0}
.hdr .sub{color:#E3E9F1;margin:0}
.meta{display:flex;flex-wrap:wrap;justify-content:center;gap:10px;margin-top:14px}
.meta div{background:rgba(255,255,255,.08);border:1px solid rgba(201,162,75,.6);border-radius:10px;padding:5px 12px;font-size:.86rem}
.meta b{color:#E2C77F}
h1,h2,h3{color:#0B2A4A !important}
.stButton button[kind="primary"]{background:#0B2A4A;border-color:#0B2A4A;color:#fff}
.stButton button[kind="primary"]:hover{background:#17406B;border-color:#C9A24B}
.stProgress > div > div > div > div{background-color:#C9A24B}
.card{background:#fff;border:1px solid #DCE2EA;border-radius:14px;padding:16px 18px;margin:8px 0;box-shadow:0 1px 3px rgba(11,42,74,.05)}
.card h4{margin:0 0 8px;color:#0B2A4A;border-left:4px solid #C9A24B;padding-left:8px}
[data-testid="stMetric"]{background:#fff;border:1px solid #DCE2EA;border-top:3px solid #C9A24B;border-radius:12px;padding:10px 14px}
[data-testid="stSidebar"]{background:#F0F3F8;border-right:4px solid #C9A24B}
.pill{display:inline-block;border-radius:999px;padding:3px 12px;font-weight:700;font-size:.85rem;color:#fff}
.pill.self{background:#2E8B57}.pill.staff{background:#D9822B}.pill.amb{background:#8A97A8}.pill.bad{background:#C0392B}
.mono{font-family:ui-monospace,Consolas,monospace;font-size:.88rem;background:#F0F3F8;border:1px solid #DCE2EA;padding:8px 10px;border-radius:8px;word-break:break-word;margin-top:4px}
.tok{background:#0B2A4A;color:#fff;border-radius:4px;padding:0 4px}
mark{background:#C0392B;color:#fff;border-radius:4px;padding:0 3px}
.steprow{border-left:3px solid #C9A24B;padding:6px 12px;margin:8px 0;background:#F0F3F8;border-radius:0 8px 8px 0}
.steprow small{color:#5B6B80}
.flow{display:flex;align-items:center;justify-content:center;flex-wrap:wrap;gap:8px;margin:8px 0}
.node{background:#F0F3F8;border:2px solid #DCE2EA;border-radius:12px;padding:10px 14px;text-align:center;min-width:120px;font-size:.9rem;color:#0B2A4A;font-weight:600}
.node small{display:block;color:#5B6B80;font-size:.75rem;font-weight:400}
.node.on{border-color:#C9A24B;background:#FFF8E6;box-shadow:0 0 16px rgba(201,162,75,.55)}
.node.selfon{border-color:#2E8B57;background:#E8F5EE;box-shadow:0 0 16px rgba(46,139,87,.45)}
.node.staffon{border-color:#D9822B;background:#FCEFE2;box-shadow:0 0 16px rgba(217,130,43,.45)}
.arrow{color:#C9A24B;font-size:1.3rem;font-weight:700}
.branch{font-size:.78rem;color:#5B6B80;text-align:center}
.stack{display:flex;height:34px;border-radius:8px;overflow:hidden;font-size:.8rem;font-weight:700;margin:4px 0 12px}
.stack div{display:flex;align-items:center;justify-content:center;color:#fff}
.chip{display:inline-block;margin:3px;padding:3px 9px;border-radius:999px;font-size:.82rem;font-family:ui-monospace,monospace}
.pos{background:#E8F5EE;border:1px solid #2E8B57;color:#1E5E3A}.neg{background:#FCEFE2;border:1px solid #D9822B;color:#8A4A0E}
table.t2{width:100%;border-collapse:collapse;font-size:.92rem}
table.t2 th{background:#0B2A4A;color:#fff;padding:8px;text-align:center}
table.t2 td{padding:8px;border-bottom:1px solid #DCE2EA;text-align:center}
table.t2 tr.hl td{background:#FFF8E6;font-weight:700;border-bottom:2px solid #C9A24B}
.hyp{border-radius:12px;padding:14px 16px}
.hyp.ok{background:#E8F5EE;border:1px solid #2E8B57}.hyp.no{background:#FBEAE8;border:1px solid #C0392B}
.log{font-family:ui-monospace,monospace;font-size:.86rem;background:#F0F3F8;border:1px solid #DCE2EA;border-radius:10px;padding:12px;min-height:110px;line-height:1.9}
.note{font-size:.82rem;color:#5B6B80;font-style:italic}
.ftr{background:#0B2A4A;color:#CFD8E3;text-align:center;padding:16px;border-radius:12px;border-top:4px solid #C9A24B;margin-top:28px;font-size:.86rem}
.ftr b{color:#E2C77F}
</style>""", unsafe_allow_html=True)


def md(s):
    st.markdown(s, unsafe_allow_html=True)


def card(title, body):
    md(f'<div class="card"><h4>{title}</h4>{body}</div>')


def pill(kind, text):
    return f'<span class="pill {kind}">{text}</span>'


NAMES = " · ".join(f"{n} ({i})" for n, i in INFO["students"])

# ================= Header =================
if LOGO.exists():
    b64 = base64.b64encode(LOGO.read_bytes()).decode()
    logo_html = f'<img src="data:image/png;base64,{b64}" alt="Effat University">'
else:
    logo_html = '<div class="wm"><div class="ar">جامعة عفت</div><div class="en">EFFAT UNIVERSITY</div></div>'

md(f'''<div class="top">{logo_html}
<div class="dept">{INFO["department"]}<span class="sep">|</span>{INFO["program"]}<span class="sep">|</span>{INFO["location"]}</div></div>
<div class="hdr">
<h1>Learning from Ticket Resolutions</h1>
<p class="sub">Confidence-Based Triage to Reduce IT Helpdesk Workload</p>
<div class="meta"><div><b>Course:</b> {INFO["course"]}: {INFO["course_title"]}</div><div><b>Instructor:</b> {INFO["instructor"]}</div><div>{NAMES}</div></div>
</div>''')

# ================= Preprocessing =================
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]+")


def preprocess(raw):
    tweets = [s.strip() for s in raw.split("\n") if s.strip()]
    steps = []
    t = " ".join(tweets)
    steps.append(("1. Extraction", t, f"{len(tweets)} customer message(s) before the first reply joined into one request"))
    t = re.sub(r"https?://\S+", "<url>", t)
    steps.append(("3a. Links → ⟨url⟩", t, ""))
    t = re.sub(r"@\w+", "<user>", t)
    steps.append(("3b. User handles → ⟨user⟩", t, ""))
    t = EMOJI.sub("", t)
    steps.append(("3c. Emojis removed", t, ""))
    t = re.sub(r"\s+", " ", t.lower()).strip()
    steps.append(("3d. Lowercased (stopwords kept, e.g. “how do i”)", t, ""))
    words = len(t.split())
    letters = [c for c in t if c.isalpha()]
    latin = [c for c in letters if "a" <= c <= "z"]
    en = bool(letters) and len(latin) / len(letters) > 0.8
    return {"steps": steps, "clean": t, "words": words, "len_ok": words >= 3, "en": en}


def show_tokens(t):
    s = H.escape(t)
    for tok in ("url", "user"):
        s = s.replace(f"&lt;{tok}&gt;", f'<span class="tok">&lt;{tok}&gt;</span>')
    return s


# ================= Labelling (simplified) =================
def label_reply(r):
    t = r.lower()
    s = bool(re.search(r"https?://|<url>|support\.apple\.com", t)) or \
        bool(re.search(r"\b(go to|tap|open|try|settings|steps?|restart|reset)\b", t))
    stf = bool(re.search(r"\b(dm|direct message|private message|send us a message|serial number|"
                         r"which (device|version|model)|what version)\b", t))
    if s:
        return "self", ("Gives steps/link first, then offers more help → guidance comes first" if stf
                        else "Gives steps or a help link the customer can follow alone")
    if stf:
        return "staff", "Moves the case to private messages or asks for details without a fix"
    return "amb", "Neither steps nor a hand-off → excluded from the dataset"


# ================= Policy gate (approximation) =================
GATE = [("Hacked account", r"\bhack(ed|er|ing)?\b"), ("Phishing", r"\bphish(ing|ed)?\b"),
        ("Unauthorized purchase", r"\bunauthori[sz]ed\b"), ("Malware", r"\bmalware\b"),
        ("Password in message", r"\bpassword\s*:\s*\S+")]


def gate(text):
    hits = [n for n, p in GATE if re.search(p, text, re.I)]
    out = H.escape(text)
    for _, p in GATE:
        out = re.sub(p, lambda m: f"<mark>{m.group(0)}</mark>", out, flags=re.I)
    return hits, out


# ================= Classifier =================
W = {"how": .4, "how do": .9, "do i": .6, "how to": .8, "turn off": .7, "settings": .6, "update": .5,
     "ios": .3, "keyboard": .4, "battery": .3, "bug": .3, "change": .3, "is there": .4,
     "account": -1.1, "charged": -1.4, "refund": -1.4, "broken": -.9, "repair": -.9, "replace": -.8,
     "cracked": -1, "warranty": -.9, "billing": -1.1, "apple id": -.6, "order": -.8, "store": -.4,
     "dm": -.3, "help": -.2}
BIAS = -0.65


def demo_score(clean):
    tk = re.sub(r"[^a-z0-9<>' ]", " ", clean).split()
    feats = []
    for i, w in enumerate(tk):
        if w in W:
            feats.append((w, W[w]))
        if i < len(tk) - 1 and f"{w} {tk[i + 1]}" in W:
            feats.append((f"{w} {tk[i + 1]}", W[f"{w} {tk[i + 1]}"]))
    z = BIAS + sum(v for _, v in feats)
    return float(1 / (1 + np.exp(-z))), feats


@st.cache_resource
def load_model(path):
    if not Path(path).exists():
        return None
    import joblib
    return joblib.load(path)


def self_index(model):
    cls = list(model.classes_)
    for c in ("self-service", "self_service", "self", 1, True):
        if c in cls:
            return cls.index(c)
    return len(cls) - 1


def explain_real(model, clean):
    try:
        steps = list(model.named_steps.values())
        vec, clf = steps[0], steps[-1]
        X = vec.transform([clean])
        names, coef = vec.get_feature_names_out(), clf.coef_[0]
        sign = 1 if self_index(model) == 1 else -1
        out = [(names[i], round(float(sign * X[0, i] * coef[i]), 3)) for i in X.nonzero()[1]]
        return sorted(out, key=lambda x: -abs(x[1]))[:12]
    except Exception:
        return []


# ================= Sidebar =================
STEPS = ["Overview", "1. Data", "2. Preprocess", "3. Labels", "4. Policy Gate",
         "5. Classifier", "6. Threshold", "7. Results", "▶ Live Demo"]
if "step" not in st.session_state:
    st.session_state.step = STEPS[0]


def move(d):
    i = STEPS.index(st.session_state.step)
    st.session_state.step = STEPS[max(0, min(len(STEPS) - 1, i + d))]


with st.sidebar:
    if LOGO.exists():
        st.image(str(LOGO), use_container_width=True)
    st.markdown("### 🧭 Process steps")
    st.radio("Step", STEPS, key="step", label_visibility="collapsed")
    st.progress((STEPS.index(st.session_state.step) + 1) / len(STEPS))
    st.divider()
    st.markdown("### ⚙️ Model")
    model_path = st.text_input("Trained M3 pipeline (optional)", "m3_pipeline.joblib")
    MODEL = load_model(model_path)
    if MODEL is None:
        st.info("Using illustrative word weights, not the trained model.")
    else:
        st.success("Trained M3 loaded ✅")
    st.divider()
    st.caption(f"{INFO['course']}: {INFO['course_title']}  \n{INFO['instructor']}")


def score(text):
    clean = preprocess(text)["clean"]
    if MODEL is None:
        p, feats = demo_score(clean)
        return p, feats, clean, "illustrative weights"
    p = float(MODEL.predict_proba([clean])[0][self_index(MODEL)])
    return p, explain_real(MODEL, clean), clean, "trained M3"


def flow_html(active=None, kind="on"):
    def node(k, title, sub=""):
        cls = "node" + (f" {kind}" if k == active else "")
        return f'<div class="{cls}">{title}<small>{sub}</small></div>'
    a = '<span class="arrow">→</span>'
    return ('<div class="flow">' + node("req", "📨 Support request") + a +
            f'<div>{node("gate", "🛡️ Stage 1", "Policy gate: security threat?")}<div class="branch">yes → IT staff</div></div>' + a +
            node("clf", "🧠 Stage 2", "Classifier estimates p(x)") + a +
            f'<div>{node("dec", "⚖️ Stage 3", "p(x) ≥ τ ?")}<div class="branch">no → IT staff</div></div>' + a +
            node("self", "📘 Self-service", "guidance sent to requester") + '</div>' +
            '<div class="flow">' + node("staff", "👨‍💻 IT staff", "handled as today") + '</div>')


def example_input(examples, key, label, height=100, single=False):
    ex = st.selectbox("Examples", list(examples), key=f"{key}_ex")
    if single:
        return st.text_input(label, examples[ex], key=f"{key}_{ex}")
    return st.text_area(label, examples[ex], key=f"{key}_{ex}", height=height)


# ================= Pages =================
def page_overview():
    st.header("The problem")
    st.caption("Every IT helpdesk request must be triaged: can the requester solve it with existing "
               "guidance, or must a technician act?")
    c1, c2 = st.columns(2)
    with c1:
        card("❌ Existing classifiers", "Predict a <b>category, product, or queue</b>, not whether a human is "
             "needed. They predict for every request, even when uncertain, and report a single accuracy "
             "figure that hides costly confident errors.")
    with c2:
        card("✅ Our approach", "Triage as a <b>selective decision</b>: send a request to self-service "
             "<b>only when confident</b>; leave every other request with staff. Suspected security threats "
             "go to staff by a fixed rule before any model runs.")
    st.subheader("System architecture (Fig. 1)")
    md(flow_html())
    c1, c2 = st.columns(2)
    with c1:
        card("RQ1 / H1", "Can request text tell whether staff action is needed? M3 must beat three simple "
             "baselines by <b>≥ 0.05 macro-F1</b> on the test set.")
    with c2:
        card("RQ2 / H2", "At τ chosen on the calibration set, handle <b>≥ 50%</b> of self-serviceable "
             "requests with <b>≤ 5%</b> of self-service decisions wrong.")


def page_data():
    st.header("Step 1 — Dataset")
    st.caption("Customer Support on Twitter (Thought Vector, Kaggle, CC BY-NC-SA 4.0) → Apple support "
               "conversations, loaded from the TNE-AI version on Hugging Face.")
    c = st.columns(4)
    c[0].metric("Tweets in full corpus", "3M+")
    c[1].metric("Apple support conversations", "76,639")
    c[2].metric("Working set N", "61,155")
    c[3].metric("Self-service share", "34.5%")

    st.subheader("Conversations remaining after each step (Table I)")
    last = "Working set N (ambiguous removed: 10,433)"
    t1 = pd.DataFrame({"Step": ["Apple Support conversations", "With request and reply", "Three words or more",
                                "English", "After removing duplicates", "After policy gate (removed: 519)", last],
                       "Conversations": [76639, 76249, 75556, 72366, 72107, 71588, 61155]})
    bars = alt.Chart(t1).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Conversations:Q", title=None, scale=alt.Scale(domain=[0, 85000])),
        y=alt.Y("Step:N", sort=None, title=None),
        color=alt.condition(alt.datum.Step == last, alt.value(GOLD), alt.value(NAVY)),
        tooltip=["Step", alt.Tooltip("Conversations:Q", format=",")])
    labels = bars.mark_text(align="left", dx=4).encode(
        text=alt.Text("Conversations:Q", format=","), color=alt.value(NAVY))
    st.altair_chart((bars + labels).properties(height=280), use_container_width=True)

    st.subheader("Labels and splits")
    st.caption("Self-service vs staff (always predicting staff would be right 65.5% of the time)")
    md('<div class="stack"><div style="width:34.5%;background:#2E8B57">Self-service 21,093</div>'
       '<div style="width:65.5%;background:#D9822B">Staff 40,062</div></div>')
    st.caption("Training / Calibration / Test (same label mix in each; every near-duplicate group kept in one set)")
    md('<div class="stack"><div style="width:70%;background:#0B2A4A">Training 42,794</div>'
       '<div style="width:15%;background:#C9A24B;color:#0B2A4A">Cal 9,172</div>'
       '<div style="width:15%;background:#7A8CA5">Test 9,189</div></div>')


def page_preprocess():
    st.header("Step 2 — Preprocessing")
    st.caption("Each raw conversation becomes one clean request. Each line counts as a separate tweet.")
    raw = example_input({
        "Split tweets + link": "@AppleSupport my iPhone keyboard keeps replacing i with A [?] 😡\n"
                               "it started after the update https://t.co/abc123",
        "Too short": "help 🙏",
        "Non-English": "@AppleSupport مشكلة في الايفون بعد التحديث",
    }, "pp", "Customer messages (one tweet per line)")
    r = preprocess(raw)
    for name, t, note in r["steps"]:
        md(f'<div class="steprow"><b>{name}</b>{"<br><small>" + note + "</small>" if note else ""}'
           f'<div class="mono">{show_tokens(t)}</div></div>')
    md(f'<div class="steprow"><b>4. Length ≥ 3 words</b> — {r["words"]} words '
       f'{"✅ kept" if r["len_ok"] else "❌ removed"}</div>')
    md(f'<div class="steprow"><b>5. Language</b> — {"English ✅ kept" if r["en"] else "Non-English ❌ removed"} '
       f'<small>(the study used automatic language detection)</small></div>')
    st.subheader("Remaining steps")
    for s in ["<b>6. Duplicates</b> — identical requests kept once",
              "<b>7. Policy gate</b> — requests suggesting a security threat removed and counted (519)",
              "<b>8. Labelling</b> — ambiguous conversations removed (10,433)",
              "<b>9. Near-duplicates</b> — TF-IDF cosine similarity ≥ 0.9 grouped together",
              "<b>10. Splitting</b> — 70 / 15 / 15, groups never split",
              "<b>11. Features</b> — TF-IDF word and word-pair scores, learned from training only"]:
        md(f'<div class="steprow">{s}</div>')


def page_labels():
    st.header("Step 3 — Labelling from the first reply")
    st.caption("The label comes from what the support team's first reply did, not from what the request "
               "was about. The reply creates the label and is never a model input.")
    c = st.columns(3)
    with c[0]:
        card(pill("self", "self-service"), "Reply gives steps or a help link. Steps + “message us if you need "
             "more help” still count, because the guidance comes first.")
    with c[1]:
        card(pill("staff", "staff"), "Reply moves the customer to private messages, or asks for account or "
             "device details without a fix.")
    with c[2]:
        card(pill("amb", "ambiguous"), "Reply does neither, so it is excluded (14.6% of conversations).")
    st.subheader("Try it: label a support reply")
    reply = example_input({
        "Steps + link": "Let's fix that. Go to Settings > General > Keyboard and turn off Predictive. "
                        "More here: https://support.apple.com/HT201234",
        "Move to DM": "We'd like to look into this with you. Send us a DM and we'll continue there.",
        "Steps + DM": "Try restarting your iPhone first. If it still happens, DM us and we'll help further.",
        "Ambiguous": "Thanks for reaching out! We're happy to hear that.",
    }, "lb", "Support team's first reply")
    lab, why = label_reply(reply)
    name = {"self": "self-service", "staff": "staff", "amb": "ambiguous"}[lab]
    md(f'{pill(lab, name)} <span style="color:{MUT}">— {why}</span>')
    md('<p class="note">Simplified version of the labelling rules, for demonstration. In the study, rules were '
       'written after reading 100 random replies and use only action cues, never product or problem words.</p>')


def page_gate():
    st.header("Step 4 — Stage 1: Policy gate")
    st.caption("A fixed rule sends suspected security threats straight to staff, so this protection does not "
               "depend on the model's confidence. Ordinary access problems, such as a forgotten password, "
               "pass to the classifier.")
    text = example_input({
        "Hacked": "my apple id got hacked and someone changed my email",
        "Password with colon": "cant log in, my password: Apple123 doesnt work",
        "Forgotten password (ordinary)": "i forgot my password and cant sign in to icloud",
        "Missed: hijacked": "my account was hijacked yesterday",
        "Missed: purchase i never made": "someone got into my iphone and made a purchase i never made",
        "Missed: my password is": "my password is apple123 and it stopped working",
    }, "gt", "Request")
    hits, marked = gate(text)
    md(f'<div class="mono">{marked}</div>')
    md(f'<p>{pill("bad", "🚨 Threat → IT staff") + " matched: " + ", ".join(hits) if hits else pill("self", "✅ Passes to classifier")}</p>')
    md('<p class="note">Gate patterns here approximate the rules described in the paper.</p>')
    c = st.columns(3)
    c[0].metric("Requests removed", "519", "0.7% of 72,107", delta_color="off")
    c[1].metric("Audit threats caught", "9 / 50", "18%", delta_color="inverse")
    c[2].metric("Ordinary requests wrongly stopped", "0 / 50", "incl. 20 near-threat access problems",
                delta_color="off")
    card("Why it misses threats", "Fixed words miss threats phrased differently, such as “hijacked”, "
         "“someone got into my iphone”, “a purchase I never made”, and passwords written as “my password is” "
         "rather than with a colon. In use it would need a trained threat detector or staff review of "
         "high-risk topics.")


def page_classifier():
    st.header("Step 5 — Stage 2: Classifier")
    st.caption("Four models read the customer's request. Only M3 produces a probability p(x), so only M3 is "
               "used with the threshold.")
    c = st.columns(4)
    with c[0]:
        card("M0 Majority", "Ignores the request; always predicts the most common outcome in training (staff).")
    with c[1]:
        card("M1 Keyword", "account, charged, refund, broken, replace, repair → staff; otherwise self-service.")
    with c[2]:
        card("M2 Product", "iPhone, iPad, Mac, Apple Watch, AirPods, iCloud, App Store and music services, "
             "other → that product's most common outcome.")
    with c[3]:
        card("M3 Proposed ⭐", "Logistic regression on TF-IDF word and word-pair scores → p(x). "
             "Tuned by 5-fold CV; class weights in training only.")
    st.subheader("Try it: how the models read a request")
    text = example_input({
        "iOS settings": "how do i turn off auto update on ios 11 in settings",
        "Refund": "i was charged twice for icloud storage and need a refund",
        "Cracked screen": "my screen is cracked can you repair it under warranty",
        "Keyboard bug": "my keyboard keeps replacing i with a symbol",
    }, "cl", "Request", single=True)
    p, feats, clean, src = score(text)
    chips = "".join(f'<span class="chip {"pos" if v > 0 else "neg"}">{H.escape(str(f))} {v:+.2f}</span>'
                    for f, v in feats) or \
        '<span class="note">No known words: the bias dominates, so the request leans to staff (the majority)</span>'
    md(f"<div>{chips}</div>")
    st.progress(min(max(p, 0.0), 1.0), text=f"p(x) = {p:.3f}  ({src})")
    m1 = "staff" if re.search(r"\b(account|charged|refund|broken|replace|repair)\b", clean) else "self-service"
    m3 = "self-service" if p >= 0.5 else "staff"
    k = lambda v: "self" if v == "self-service" else "staff"
    md('<table class="t2"><tr><th>M0 Majority</th><th>M1 Keyword</th><th>M2 Product</th><th>M3 at p(x) ≥ 0.5</th></tr>'
       f'<tr><td>{pill("staff", "staff")}</td><td>{pill(k(m1), m1)}</td><td>{pill("staff", "staff")}</td>'
       f'<td>{pill(k(m3), m3)}</td></tr></table>')
    md('<p class="note">🟢 pushes toward self-service · 🟠 pushes toward staff. M2 always gives staff because staff '
       'was the most common outcome for every product in training. '
       + ("Word weights are illustrative, not the trained coefficients." if MODEL is None else
          "Contributions = TF-IDF score × trained coefficient.") + '</p>')


def cov_s(t):
    return max(0.0, 0.68 * max(0.0, (0.965 - t) / 0.465) ** 1.7)


def risk_s(t):
    return None if t > 0.9 else 0.457 - (0.457 - 0.25) * ((t - 0.5) / 0.4) ** 0.8


def rc_chart(df, tau, ymax=0.7):
    dom = ["Self-serviceable handled (coverage)", "Wrong self-service decisions R(τ)"]
    lines = alt.Chart(df).mark_line(strokeWidth=3).encode(
        x=alt.X("tau:Q", title="Confidence threshold τ", scale=alt.Scale(domain=[0.5, 0.99])),
        y=alt.Y("share:Q", title="Share of requests", scale=alt.Scale(domain=[0, ymax]), axis=alt.Axis(format="%")),
        color=alt.Color("series:N", title=None, scale=alt.Scale(domain=dom, range=[SELF, STAFF]),
                        legend=alt.Legend(orient="bottom")))
    limit = alt.Chart(pd.DataFrame({"y": [0.05]})).mark_rule(color=BAD, strokeDash=[6, 4]).encode(y="y:Q")
    vline = alt.Chart(pd.DataFrame({"x": [tau]})).mark_rule(color=GOLD, strokeWidth=2.5).encode(x="x:Q")
    return (lines + limit + vline).properties(height=320)


def page_threshold():
    st.header("Step 6 — Stage 3: Selective decision")
    st.caption("If p(x) ≥ τ the requester receives self-service guidance; otherwise the request goes to staff. "
               "τ* is the lowest τ (0.50–0.99) with R(τ) ≤ 5% on the calibration set, then applied unchanged "
               "to the test set.")
    tau = st.slider("Threshold τ", 0.50, 0.99, 0.50, 0.01)
    rows = []
    for t in np.round(np.arange(0.50, 0.9901, 0.005), 3):
        rows.append({"tau": t, "share": cov_s(t), "series": "Self-serviceable handled (coverage)"})
        r = risk_s(t)
        if r is not None:
            rows.append({"tau": t, "share": r, "series": "Wrong self-service decisions R(τ)"})
    st.altair_chart(rc_chart(pd.DataFrame(rows), tau), use_container_width=True)
    c = st.columns(2)
    c[0].metric("Self-serviceable handled ≈", f"{cov_s(tau):.1%}")
    r = risk_s(tau)
    c[1].metric("Wrong decisions R ≈", "n/a (< 50 decisions)" if r is None else f"{r:.1%}")
    md('<p class="note">Schematic curve anchored to reported values: self-service recall 0.68 and R = 45.7% at '
       'τ = 0.50 (test); R ≥ 23% at every τ with ≥ 50 decisions (calibration); coverage 0.03% at τ* = 0.96 '
       '(test). Not the actual Fig. 3a.</p>')

    st.subheader("Sample requests at this τ")
    samples = ["how do i turn off auto update on ios 11 in settings", "how to change keyboard settings on iphone",
               "is there a battery bug in the new update", "my apple id account is locked",
               "i was charged twice and need a refund"]
    trs = ""
    for s in samples:
        p = score(s)[0]
        dec = pill("self", "self-service") if p >= tau else pill("staff", "staff")
        trs += f'<tr><td style="text-align:left">{s}</td><td>{p:.2f}</td><td>{dec}</td></tr>'
    md(f'<table class="t2"><tr><th style="text-align:left">Request</th><th>p(x)</th><th>Decision</th></tr>{trs}</table>')

    c = st.columns(2)
    c[0].metric("τ*", "0.96", "chosen from only 2 calibration decisions", delta_color="off")
    c[1].metric("Test coverage at τ*", "0.03%", "1 decision / 3,112 self-serviceable", delta_color="off")

    with st.expander("📈 Compute the real curve from your calibration predictions"):
        st.write("Upload a CSV with columns `p` (probability of self-service) and `label` (1 = self-service, 0 = staff).")
        up = st.file_uploader("Predictions CSV", type="csv", key="rc_up")
        limit = st.select_slider("Error limit", [0.02, 0.05, 0.10], value=0.05, format_func=lambda v: f"{v:.0%}")
        min_n = st.number_input("Minimum self-service decisions (1 = rule used in the paper)", 1, 1000, 1)
        if up:
            d = pd.read_csv(up)
            p, y = d["p"].to_numpy(float), d["label"].to_numpy(int)
            res, rows = [], []
            for t in np.round(np.arange(0.50, 1.00, 0.01), 2):
                A = p >= t
                n = int(A.sum())
                cov = (A & (y == 1)).sum() / max((y == 1).sum(), 1)
                risk = (A & (y == 0)).sum() / n if n else np.nan
                res.append({"τ": t, "decisions": n, "coverage": cov, "R": risk})
                rows.append({"tau": t, "share": cov, "series": "Self-serviceable handled (coverage)"})
                if n >= 50:
                    rows.append({"tau": t, "share": risk, "series": "Wrong self-service decisions R(τ)"})
            res = pd.DataFrame(res)
            ok = res[(res["R"] <= limit) & (res["decisions"] >= min_n)]
            t_star = float(ok.iloc[0]["τ"]) if not ok.empty else 0.99
            if ok.empty:
                st.error(f"No τ reaches R ≤ {limit:.0%} with at least {min_n} decisions.")
            else:
                b = ok.iloc[0]
                st.success(f"τ* = {b['τ']:.2f} — coverage {b['coverage']:.2%} — R = {b['R']:.1%} "
                           f"from {int(b['decisions'])} decision(s)")
            st.altair_chart(rc_chart(pd.DataFrame(rows), t_star, 1.0), use_container_width=True)
            st.caption("The error line is shown only where M3 made at least 50 self-service decisions, as in Fig. 3a.")
            st.dataframe(res, hide_index=True, use_container_width=True)


def page_results():
    st.header("Step 7 — Results (test set)")
    st.subheader("Table II — RQ1 (p(x) ≥ 0.5 for M3)")
    md('<table class="t2"><tr><th rowspan="2">Model</th><th colspan="2">Self-service</th><th colspan="2">Staff</th>'
       '<th rowspan="2">Macro-F1</th></tr><tr><th>P</th><th>R</th><th>P</th><th>R</th></tr>'
       '<tr><td>M0 Majority</td><td>–</td><td>0.00</td><td>0.66</td><td>1.00</td><td>0.40</td></tr>'
       '<tr><td>M1 Keyword</td><td>0.34</td><td>0.97</td><td>0.65</td><td>0.03</td><td>0.28</td></tr>'
       '<tr><td>M2 Product</td><td>–</td><td>0.00</td><td>0.66</td><td>1.00</td><td>0.40</td></tr>'
       '<tr class="hl"><td>M3 Proposed</td><td>0.54</td><td>0.68</td><td>0.81</td><td>0.71</td><td>0.68</td></tr>'
       '</table><p class="note">P: precision, R: recall. –: the model never predicts that label.</p>')
    f1 = pd.DataFrame({"Model": ["M0 Majority", "M1 Keyword", "M2 Product", "M3 Proposed"],
                       "Macro-F1": [0.40, 0.28, 0.40, 0.68]})
    bars = alt.Chart(f1).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Macro-F1:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("Model:N", sort=None, title=None),
        color=alt.condition(alt.datum.Model == "M3 Proposed", alt.value(GOLD), alt.value(NAVY)))
    txt = bars.mark_text(align="left", dx=4).encode(text=alt.Text("Macro-F1:Q", format=".2f"), color=alt.value(NAVY))
    st.altair_chart((bars + txt).properties(height=180), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        md('<div class="hyp ok"><h4>✅ H1 holds</h4>Macro-F1 0.680 vs 0.398 (M0/M2): gain <b>+0.282</b> '
           '(95% CI 0.271–0.294). M2 made the same predictions as M0, so the product alone says nothing. '
           'With ambiguous labelled staff: +0.259 (95% CI 0.248–0.269).</div>')
    with c2:
        md('<div class="hyp no"><h4>❌ H2 rejected</h4>R = 45.7% at τ = 0.50 (test); R ≥ 23% at every τ with '
           '≥ 50 decisions (calibration). τ* = 0.96 gave 1 test decision (0.03% coverage), too few for a CI. '
           'Same result at 2% and 10% limits.</div>')
    card("Calibration (Fig. 3b)", "M3 overestimates self-service: requests with an average p(x) of 0.92 were "
         "self-service only <b>72%</b> of the time. Recalibrating p(x) would not remove the errors, because it "
         "changes the scores without changing which requests rank highest.")
    card("Why errors stay high: the labels",
         "Requests about the same iOS keyboard bug (the letter “i” replaced by other symbols) were answered "
         "differently:<div class='mono'>Agent A → help link " + pill("self", "self-service") + "</div>"
         "<div class='mono'>Agent B → move to private messages " + pill("staff", "staff") + "</div>"
         "<p>No model that reads only the request can separate such cases. <b>Future work:</b> labels from "
         "final resolutions, a trained threat detector, and real institutional helpdesk tickets in Arabic "
         "and English.</p>")


def page_live():
    st.header("▶ Live demo — the full pipeline")
    st.caption("Enter a request and watch it pass through the three stages.")
    raw = example_input({
        "iOS settings": "How do I turn off auto update on iOS 11 in Settings? 🙄 https://t.co/x1",
        "Refund": "@AppleSupport I was charged twice for iCloud and need a refund",
        "Hacked": "my apple id got hacked and someone changed my email",
        "Missed threat": "someone got into my iphone and made a purchase i never made",
    }, "lv", "Support request")
    tau = st.slider("Threshold τ", 0.50, 0.99, 0.96, 0.01, key="lv_tau")
    run = st.button("Run pipeline ▶", type="primary")
    flow_ph, log_ph = st.empty(), st.empty()
    flow_ph.markdown(flow_html(), unsafe_allow_html=True)
    if not run:
        log_ph.markdown('<div class="log">Press “Run pipeline”.</div>', unsafe_allow_html=True)
        return
    log = []

    def step(active, line, kind="on", wait=0.8):
        flow_ph.markdown(flow_html(active, kind), unsafe_allow_html=True)
        log.append(line)
        log_ph.markdown('<div class="log">' + "<br>".join(log) + "</div>", unsafe_allow_html=True)
        time.sleep(wait)

    pp = preprocess(raw)
    step("req", f"📨 Request received → cleaned: <span class='tok'>{H.escape(pp['clean'])}</span>")
    if not pp["len_ok"] or not pp["en"]:
        step(None, f"⚠️ Removed in preprocessing ({'fewer than 3 words' if not pp['len_ok'] else 'not English'})", wait=0)
        return
    hits, _ = gate(raw)
    if hits:
        step("gate", f"🛡️ Gate matched: <b>{', '.join(hits)}</b> → classifier skipped")
        step("staff", "👨‍💻 <b>Sent to IT staff</b> (does not depend on model confidence)", "staffon", 0)
        return
    step("gate", "🛡️ Gate: no threat words → passes to classifier")
    p, feats, _, src = score(raw)
    words = ", ".join(H.escape(str(f)) for f, _ in feats)
    step("clf", f"🧠 p(x) = <b>{p:.3f}</b> ({src})" + (f" from: {words}" if words else ""))
    if p >= tau:
        step("dec", f"⚖️ {p:.2f} ≥ τ = {tau:.2f}")
        step("self", "📘 <b>Self-service guidance sent to requester</b>", "selfon", 0)
    else:
        step("dec", f"⚖️ {p:.2f} < τ = {tau:.2f}")
        step("staff", "👨‍💻 <b>Stays with IT staff</b>, as today", "staffon", 0)


PAGES = dict(zip(STEPS, [page_overview, page_data, page_preprocess, page_labels, page_gate,
                         page_classifier, page_threshold, page_results, page_live]))
PAGES[st.session_state.step]()

st.write("")
c1, _, c2 = st.columns([1, 4, 1])
c1.button("← Previous", on_click=move, args=(-1,), use_container_width=True)
c2.button("Next →", on_click=move, args=(1,), use_container_width=True, type="primary")

md(f'''<div class="ftr">
<div><b>{INFO["university"]}</b> · {INFO["department"]} · {INFO["program"]}</div>
<div>{INFO["course"]}: {INFO["course_title"]} · Instructor: {INFO["instructor"]}</div>
<div>{NAMES}</div>
</div>''')
