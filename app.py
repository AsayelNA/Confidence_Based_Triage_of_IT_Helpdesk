#Asayil N. Alghamdi & Eman Swaid


import base64
import gzip
import html as H
import json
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
    "department": "Computer Science Department",
    "program": "Master of Engineering in Artificial Intelligence",
    "course": "MEAI 501",
    "course_title": "Intelligent Systems Design",
    "instructor": "Dr. Malak Abdullah",
    "students": [("Asayel Alghamdi", "G26101850"), ("Eman Swaid", "G26101901")],
}
NAVY, NAVY2, GOLD, GOLD2 = "#0B2A4A", "#17406B", "#C9A24B", "#E2C77F"
SELF, STAFF, BAD, MUT = "#2E8B57", "#D9822B", "#C0392B", "#5B6B80"
HERE = Path(__file__).parent
LOGO = HERE / "effat-logo.png"
TITLE = "Confidence-Based Triage of IT Support Requests Using First-Reply Labels"
SUBTITLE = "A Selective Prediction Approach"
TAU_STAR = 0.96

st.set_page_config(page_title="Confidence-Based Triage of IT Support Requests",
                   page_icon=":material/call_split:", layout="wide")

st.markdown("""<style>
.stApp{background:#F5F7FA}
.block-container{padding-top:4.5rem;max-width:1100px}
.top{background:#fff;text-align:center;padding:16px 20px 10px;border:1px solid #DCE2EA;border-radius:14px 14px 0 0}
.top img{height:110px;display:block;margin:6px auto 0}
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
def route_icon(px):
    return (f'<svg width="{px}" height="{px}" viewBox="0 0 140 140" role="img" aria-label="Triage icon" '
            'style="display:block;margin:0 auto">'
            '<rect width="140" height="140" rx="28" fill="#0B2A4A"/>'
            '<path d="M28 70 H62" stroke="#fff" stroke-width="10" stroke-linecap="round" fill="none"/>'
            '<path d="M62 70 C80 70 84 42 104 42" stroke="#2E9E6B" stroke-width="10" stroke-linecap="round" fill="none"/>'
            '<path d="M62 70 C80 70 84 98 104 98" stroke="#E07B39" stroke-width="10" stroke-linecap="round" fill="none"/>'
            '<circle cx="28" cy="70" r="11" fill="#C9A35B"/><circle cx="110" cy="42" r="10" fill="#2E9E6B"/>'
            '<circle cx="110" cy="98" r="10" fill="#E07B39"/></svg>')


logo_html = route_icon(84)

md(f'''<div class="top">{logo_html}
<div class="dept">{INFO["department"]}<span class="sep">|</span>{INFO["program"]}<span class="sep">|</span>{INFO["university"]}</div></div>
<div class="hdr">
<h1>{TITLE}</h1>
<p class="sub">{SUBTITLE}</p>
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


# ================= Labelling (rules from the study) =================
STEP_CUES = r"\b(?:try|tap|go to|restart|update to|turn (?:it )?(?:off|on)|follow (?:these|the) steps|here'?s how|this article|these steps)\b"
DM_CUES = r"\b(?:dm|direct message|private message|send us a dm|meet us in dm|join us in dm|reach out in dm)\b"
DETAIL_CUES = r"\b(?:which|what) (?:version|model|device)\b|\bwhat version\b|\blet us know (?:which|what|more)\b|\bmore details\b|\bserial number\b"
LINK_CUE = r"https?://\S+"


def label_reply(r):
    t = r.lower()
    if re.search(STEP_CUES, t):
        return "self", "Step 1: the reply gives steps, so guidance comes first"
    if re.search(DM_CUES, t) or re.search(DETAIL_CUES, t):
        return "staff", "Step 2: the reply moves to private messages or asks for details"
    if re.search(LINK_CUE, r):
        return "self", "Step 3: the reply gives only a link"
    return "amb", "Step 4: none of the above, so the conversation is removed"


# ================= Policy gate (rules from the study) =================
GATE = [
    ("Hacked", r"\bhack(?:ed|er|ers)\b|\bcompromised\b|\b(?:been|was|got) taken over\b|\bsomeone (?:else )?(?:logged|accessed|is using|has access|changed|stole)\b|\bstolen (?:account|apple id|card)\b|\bidentity theft\b"),
    ("Phishing", r"\bphish(?:ing|y)?\b|\bscam(?:mer|mers|s)?\b|\bfake (?:apple|login|page|site|website|email|e-mail|text|message|support|call)\b|\bspoof(?:ed|ing)?\b"),
    ("Unauthorized", r"\bunauthori[sz]ed (?:access|login|sign-?in|use|charges?|purchases?|transactions?)\b|\b(?:charges?|purchases?) (?:i|that i) did(?:n't|n\u2019t| not) (?:make|buy|authori[sz]e)\b"),
    ("Suspicious", r"\bsuspicious (?:login|sign-?in|activity|email|e-mail|text|message|link|attachment|call)\b|\b(?:unknown|unrecogni[sz]ed|strange) (?:sign-?in|login|device|location|ip)\b"),
    ("Malware", r"\bmalware\b|\bransomware\b|\bspyware\b|\bkeylogger\b|\bvirus(?:es)?\b"),
    ("Exposed password", r"\bpass(?:word|code)\s*[:=]\s*\S+"),
]


def gate(text):
    t = text.lower()
    hits = [n for n, p in GATE if re.search(p, t)]
    out = H.escape(t)
    for _, p in GATE:
        out = re.sub(p, lambda m: f"<mark>{m.group(0)}</mark>", out)
    return hits, out


# ================= Classifier: the trained M3 =================
TOKEN = re.compile(r"(?u)\b\w\w+\b")


@st.cache_resource
def load_m3():
    with gzip.open(HERE / "m3_model.json.gz", "rt") as f:
        m = json.load(f)
    return {"b": m["intercept"], "idx": {t: i for i, t in enumerate(m["terms"])},
            "terms": m["terms"], "idf": np.array(m["idf"]), "coef": np.array(m["coef"])}


M3 = load_m3()


def m3_score(clean):
    """Same as the trained TF-IDF (word + word-pair) and logistic regression pipeline."""
    w = TOKEN.findall(clean.lower())
    counts = {}
    for g in w + [f"{a} {b}" for a, b in zip(w, w[1:])]:
        if g in M3["idx"]:
            k = M3["idx"][g]
            counts[k] = counts.get(k, 0) + 1
    if not counts:
        return float(1 / (1 + np.exp(-M3["b"]))), []
    ks = np.array(list(counts))
    v = np.array([counts[k] for k in ks], float) * M3["idf"][ks]
    v /= np.linalg.norm(v)
    contrib = v * M3["coef"][ks]
    p = float(1 / (1 + np.exp(-(M3["b"] + contrib.sum()))))
    feats = sorted(((M3["terms"][k], round(float(c), 2)) for k, c in zip(ks, contrib)), key=lambda x: -abs(x[1]))
    return p, feats[:12]


# ================= Sidebar =================
STEPS = ["Overview", "1. Data", "2. Preprocess", "3. Labels", "4. Policy Gate",
         "5. Classifier", "6. Threshold", "7. Results", "▶ Live Demo"]
if "step" not in st.session_state:
    st.session_state.step = STEPS[0]


def move(d):
    i = STEPS.index(st.session_state.step)
    st.session_state.step = STEPS[max(0, min(len(STEPS) - 1, i + d))]


with st.sidebar:
    md(f'<div style="margin-bottom:8px">{route_icon(72)}</div>')
    st.markdown("### 🧭 Process steps")
    st.radio("Step", STEPS, key="step", label_visibility="collapsed")
    st.progress((STEPS.index(st.session_state.step) + 1) / len(STEPS))
    st.divider()
    st.caption("p(x) comes from the trained M3 (our logistic regression model).")
    st.divider()
    st.caption(f"{INFO['course']}: {INFO['course_title']}  \n{INFO['instructor']}")


def score(text):
    clean = preprocess(text)["clean"]
    p, feats = m3_score(clean)
    return p, feats, clean, "trained M3"


# Four test requests followed through the system in the paper
ROUTED = [
    ("received a scam email but didn’t click the link - what do i need to do now?", "not classified (gate)"),
    ("my phone is becoming really slow at processing anything pls help @AppleSupport", "staff"),
    ("if i don’t have my apple tv remote how am i suppose to put the access code from my phone onto the apple tv",
     "self-service"),
    ("i want to be able to easily turn off wifi and bluetooth", "staff"),
]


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
    card("Key findings", "M3 beat the best baseline in macro-F1 (0.680 vs 0.398), so <b>H1 holds</b>. "
         "The only threshold with ≤ 5% wrong decisions sent 1 of 9,189 test requests to self-service, so "
         "<b>H2 is rejected</b>. A hand-checked gold set showed the error is the same with hand labels: agents "
         "answered near-identical requests differently. The security gate blocked no ordinary request but caught "
         "only 9 of 50 threats.")
    c1, c2 = st.columns(2)
    with c1:
        card("RQ1 / H1", "With labels from the support team's <b>first reply</b>, can the request text tell "
             "whether staff are needed? M3 (our logistic regression model) must beat three simple baselines by "
             "<b>≥ 0.05 macro-F1</b> on the test set.")
    with c2:
        card("RQ2 / H2", "Deciding only confident requests, can M3 take work off staff? At τ chosen on the "
             "calibration set, handle <b>≥ 50%</b> of self-serviceable requests with <b>≤ 5%</b> of "
             "self-service decisions wrong.")


def page_data():
    st.header("Step 1: Dataset")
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
    st.altair_chart((bars + labels).properties(height=280), width="stretch")

    st.subheader("Labels and splits")
    st.caption("Self-service vs staff (always predicting staff would be right 65.5% of the time)")
    md('<div class="stack"><div style="width:34.5%;background:#2E8B57">Self-service 21,093</div>'
       '<div style="width:65.5%;background:#D9822B">Staff 40,062</div></div>')
    st.caption("Training / Calibration / Test (same label mix in each; every near-duplicate group kept in one set)")
    md('<div class="stack"><div style="width:70%;background:#0B2A4A">Training 42,794</div>'
       '<div style="width:15%;background:#C9A24B;color:#0B2A4A">Cal 9,172</div>'
       '<div style="width:15%;background:#7A8CA5">Test 9,189</div></div>')


def page_preprocess():
    st.header("Step 2: Preprocessing")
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
    md(f'<div class="steprow"><b>4. Length ≥ 3 words</b>: {r["words"]} words '
       f'{"✅ kept" if r["len_ok"] else "❌ removed"}</div>')
    md(f'<div class="steprow"><b>5. Language</b>: {"English ✅ kept" if r["en"] else "Non-English ❌ removed"} '
       f'<small>(the study used automatic language detection)</small></div>')
    st.subheader("Remaining steps")
    for s in ["<b>6. Duplicates</b>: identical requests kept once",
              "<b>7. Policy gate</b>: requests suggesting a security threat removed and counted (519)",
              "<b>8. Labelling</b>: ambiguous conversations removed (10,433)",
              "<b>9. Near-duplicates</b>: TF-IDF cosine similarity ≥ 0.9 grouped together",
              "<b>10. Splitting</b>: 70 / 15 / 15, groups never split",
              "<b>11. Features</b>: TF-IDF word and word-pair scores, learned from training only"]:
        md(f'<div class="steprow">{s}</div>')


def page_labels():
    st.header("Step 3: Labelling from the first reply")
    st.caption("The label comes from what the support team's first reply did, not from what the request "
               "was about. The reply creates the label and is never a model input. The rules check the reply "
               "in four steps; the first step that matches decides.")
    for s_ in ["<b>1.</b> Gives steps (try, tap, go to, restart, turn off …) → " + pill("self", "self-service"),
               "<b>2.</b> Moves to private messages (DM) or asks for details (which version, serial number …) → "
               + pill("staff", "staff"),
               "<b>3.</b> Gives only a link → " + pill("self", "self-service"),
               "<b>4.</b> None of these → " + pill("amb", "ambiguous") + " removed (10,433 conversations)"]:
        md(f'<div class="steprow">{s_}</div>')
    st.subheader("Try it: label a support reply")
    reply = example_input({
        "Steps": "Let's take a look. Go to Settings > General > Keyboard and turn off Predictive.",
        "Move to DM": "We'd like to look into this with you. Send us a DM and we'll continue there.",
        "Steps + DM": "Try restarting your iPhone first. If it still happens, send us a DM.",
        "Asks for details": "We can help. Which model and iOS version are you using?",
        "Link only": "More information here: https://support.apple.com/HT201234",
        "Ambiguous": "Thanks for reaching out! We're happy to hear that.",
    }, "lb", "Support team's first reply")
    lab, why = label_reply(reply)
    name = {"self": "self-service", "staff": "staff", "amb": "ambiguous"}[lab]
    md(f'{pill(lab, name)} <span style="color:{MUT}">{why}</span>')
    md('<p class="note">These are the exact rules used in the study. They were written after reading 100 random '
       'replies and use only action cues, never product or problem words.</p>')

    st.subheader("Gold set: are the rule labels right?")
    st.caption("200 random test conversations. Each author labelled every first reply on their own, seeing the "
               "request and reply but not the rule label. Disagreements were settled by discussion.")
    c = st.columns(3)
    c[0].metric("Authors agreed", "195 / 200", "97.5%, Cohen's κ = 0.94", delta_color="off")
    c[1].metric("Rules right", "174 / 196", "88.8% (95% CI 83.6–92.5%)", delta_color="off")
    c[2].metric("Ambiguous in gold set", "4", "excluded", delta_color="off")
    md('<table class="t2"><tr><th>Rule label ↓ / Gold label →</th><th>Self-service</th><th>Staff</th>'
       '<th>Ambiguous</th></tr>'
       '<tr><td>Self-service</td><td><b>52</b></td><td>14</td><td>3</td></tr>'
       '<tr><td>Staff</td><td>8</td><td><b>122</b></td><td>1</td></tr></table>'
       '<p class="note">Rule labels against gold labels (Table V).</p>')
    card("Where the rules go wrong",
         "<b>14 called self-service were staff:</b> a link that only hands the case to another Apple team "
         "(“Reach out to our Apple ID experts here: ⟨url⟩”), or steps that only show where to find a detail the "
         "agent asks for (“Which iOS version are you running? Go to Settings > General > About”).<br>"
         "<b>8 called staff were self-service:</b> a help article in words the step cues miss (“We have a "
         "workaround for this here”), followed by “DM us if you still need help”.")


def page_gate():
    st.header("Step 4: Stage 1: Policy gate")
    st.caption("A fixed rule sends suspected security threats straight to staff, so this protection does not "
               "depend on the model's confidence. It checks six groups of words: hacked, phishing, unauthorized, "
               "suspicious, malware, and an exposed password. Ordinary access problems, such as a forgotten "
               "password, pass to the classifier.")
    text = example_input({
        "Scam email (paper example)": ROUTED[0][0],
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
    md('<p class="note">These are the exact gate patterns used in the study.</p>')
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
    st.header("Step 5: Stage 2: Classifier")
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
        "Apple TV remote (paper)": ROUTED[2][0],
        "Wi-Fi and Bluetooth (paper)": ROUTED[3][0],
        "Slow phone (paper)": ROUTED[1][0],
        "Refund": "i was charged twice for icloud storage and need a refund",
        "Keyboard bug": "my keyboard keeps replacing i with a symbol",
    }, "cl", "Request", single=True)
    p, feats, clean, src = score(text)
    chips = "".join(f'<span class="chip {"pos" if v > 0 else "neg"}">{H.escape(str(f))} {v:+.2f}</span>'
                    for f, v in feats) or \
        '<span class="note">No known words: only the intercept is used</span>'
    md('<p style="margin:.6rem 0 .2rem"><b>What the tags are:</b> words and word pairs from this request that '
       'M3 (our logistic regression model) learned in training. They are not labels; only M3 uses them.</p>')
    md(f"<div>{chips}</div>")
    md('<p class="note" style="margin-top:.3rem"><b>The number on each tag</b> is how far that word moves the '
       'decision: its TF-IDF score in this request × the weight M3 learned for it. Positive (green) pushes toward '
       'self-service, negative (orange) toward staff. The 12 largest are shown.</p>')
    st.latex(r"p(x) = \sigma\Big(b + \sum_{j} \text{tfidf}_j(x)\, w_j\Big), \qquad "
             r"\sigma(z) = \frac{1}{1 + e^{-z}}")
    md(f'<p class="note">b is M3\'s starting value (intercept, {M3["b"]:+.2f}); w<sub>j</sub> is the weight of word '
       'j. Adding all contributions and passing the sum through σ gives a probability between 0 and 1.</p>')
    st.progress(min(max(p, 0.0), 1.0), text=f"p(x) = {p:.3f}  ({src})")
    m1 = "staff" if re.search(r"\b(account|charged|refund|broken|replace|repair)\b", clean) else "self-service"
    m3 = "self-service" if p >= 0.5 else "staff"
    k = lambda v: "self" if v == "self-service" else "staff"
    md('<table class="t2"><tr><th>M0 Majority</th><th>M1 Keyword</th><th>M2 Product</th><th>M3 at p(x) ≥ 0.5</th></tr>'
       f'<tr><td>{pill("staff", "staff")}</td><td>{pill(k(m1), m1)}</td><td>{pill("staff", "staff")}</td>'
       f'<td>{pill(k(m3), m3)}</td></tr></table>')
    md('<p class="note">M0 always says staff (the most common outcome). M1 says staff if the request has '
       'account, charged, refund, broken, replace or repair. M2 always gives staff because staff was the most '
       'common outcome for every product in training. Only M3 reads the words above.</p>')


@st.cache_data
def tau_curve():
    return pd.read_csv(HERE / "tau_curve.csv")


def rc_chart(df, tau):
    dom = ["Self-serviceable handled (coverage)", "Wrong self-service decisions R(τ)"]
    lines = alt.Chart(df).mark_line(strokeWidth=3).encode(
        x=alt.X("tau:Q", title="Confidence threshold τ", scale=alt.Scale(domain=[0.5, 0.99])),
        y=alt.Y("share:Q", title="Share", scale=alt.Scale(domain=[0, 0.7]), axis=alt.Axis(format="%")),
        color=alt.Color("series:N", title=None, scale=alt.Scale(domain=dom, range=[SELF, STAFF]),
                        legend=alt.Legend(orient="bottom")))
    limit = alt.Chart(pd.DataFrame({"y": [0.05]})).mark_rule(color=BAD, strokeDash=[6, 4]).encode(y="y:Q")
    vline = alt.Chart(pd.DataFrame({"x": [tau]})).mark_rule(color=GOLD, strokeWidth=2.5).encode(x="x:Q")
    return (lines + limit + vline).properties(height=320)


def page_threshold():
    st.header("Step 6: Stage 3: Selective decision")
    st.caption("If p(x) ≥ τ the requester receives self-service guidance; otherwise the request goes to staff. "
               "τ* is the lowest τ (0.50–0.99) with R(τ) ≤ 5% on the calibration set, then applied unchanged "
               "to the test set.")
    d = tau_curve()
    tau = st.slider("Threshold τ", 0.50, 0.99, 0.50, 0.01)
    rows = []
    for r in d.itertuples():
        rows.append({"tau": r.tau, "share": r.handled_test, "series": "Self-serviceable handled (coverage)"})
        if r.n_test >= 50:
            rows.append({"tau": r.tau, "share": r.wrong_test, "series": "Wrong self-service decisions R(τ)"})
    st.altair_chart(rc_chart(pd.DataFrame(rows), tau), width="stretch")
    r = d.iloc[(d["tau"] - tau).abs().argmin()]
    n, wrong = int(r.n_test), int(round(r.wrong_test * r.n_test))
    c = st.columns(3)
    c[0].metric("Sent to self-service", f"{n:,}", f"of 9,189 test requests", delta_color="off")
    c[1].metric("Self-serviceable handled", f"{r.handled_test:.2%}", "of 3,112", delta_color="off")
    c[2].metric("Wrong decisions R(τ)", f"{wrong:,} ({r.wrong_test:.0%})" if n else "none decided")
    md('<p class="note">Real test-set values from the study (Fig. 3a). The error line is shown only where M3 '
       'made at least 50 self-service decisions. The dashed line is the 5% limit of H2.</p>')

    st.subheader("Test requests sent to self-service (Table III)")
    md('<table class="t2"><tr><th>τ</th><th>Sent to self-service</th><th>Wrong</th></tr>'
       '<tr><td>0.50</td><td>3,909</td><td>1,785 (46%)</td></tr>'
       '<tr><td>0.70</td><td>1,408</td><td>497 (35%)</td></tr>'
       '<tr><td>0.90</td><td>54</td><td>15 (28%)</td></tr>'
       '<tr class="hl"><td>0.96 (τ*)</td><td>1</td><td>0</td></tr></table>'
       '<p class="note">All other test requests (out of 9,189) go to staff.</p>')
    card("Why only one request passed at τ* = 0.96",
         "M3 is rarely that confident, and even its most confident requests have mixed labels. τ* was chosen "
         "from only 2 calibration decisions, so it decided almost nothing on the test set.")

    st.subheader("The paper's four requests at this τ (Table IV)")
    trs = ""
    for req, lab in ROUTED:
        hits, _ = gate(req)
        if hits:
            trs += (f'<tr><td style="text-align:left">{H.escape(req)}</td><td>stopped</td><td>–</td>'
                    f'<td>{pill("staff", "staff")}</td><td>{lab}</td></tr>')
            continue
        p = score(req)[0]
        dec = pill("self", "self-service") if p >= tau else pill("staff", "staff")
        trs += (f'<tr><td style="text-align:left">{H.escape(req)}</td><td>passed</td><td>{p:.3f}</td>'
                f'<td>{dec}</td><td>{lab}</td></tr>')
    md('<table class="t2"><tr><th style="text-align:left">Request</th><th>Gate</th><th>p(x)</th>'
       f'<th>Route</th><th>First-reply label</th></tr>{trs}</table>')
    md('<p class="note">The Wi-Fi request is a classification error: at 0.5, M3 calls it self-service, but the '
       'agent asked which device the customer used; τ* still routes it to staff. The Apple TV reply was a link '
       'to another support team, which the rules count as self-service.</p>')


def page_results():
    st.header("Step 7: Results (test set)")
    st.subheader("Table II: RQ1 (p(x) ≥ 0.5 for M3)")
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
    st.altair_chart((bars + txt).properties(height=180), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        md('<div class="hyp ok"><h4>✅ H1 holds</h4>Macro-F1 0.680 vs 0.398 (M0/M2): gain <b>+0.282</b> '
           '(95% CI 0.271–0.294). M2 made the same predictions as M0, so the product alone says nothing. '
           'With ambiguous labelled staff: +0.259 (95% CI 0.248–0.269).</div>')
    with c2:
        md('<div class="hyp no"><h4>❌ H2 rejected</h4>R = 45.7% at τ = 0.50 (test); R ≥ 23% at every τ with '
           '≥ 50 decisions (calibration). τ* = 0.96 sent 1 of 9,189 test requests to self-service (0.03% '
           'coverage), too few for a CI. Same result at 2% and 10% limits.</div>')
    card("Calibration (Fig. 3b)", "M3 overestimates self-service: requests with an average p(x) of 0.92 were "
         "self-service only <b>72%</b> of the time. Recalibrating p(x) would not remove the errors, because it "
         "changes the scores without changing which requests rank highest.")
    st.subheader("Gold set: does correcting the labels help M3?")
    md('<table class="t2"><tr><th>196 gold-set requests, p(x) ≥ 0.5</th><th>Rule labels</th><th>Gold labels</th></tr>'
       '<tr><td>M3 macro-F1</td><td>0.716</td><td>0.689</td></tr>'
       '<tr><td>Wrong of 80 self-service decisions</td><td>41.2%</td><td>47.5%</td></tr></table>')
    card("Answer: no", "With 80 decisions the difference is within chance, but the error is not lower with hand-checked "
         "labels. The high self-service error is <b>not</b> an artefact of the labelling rules.")
    card("Why errors stay high: the labels",
         "Requests about the same iOS keyboard bug (the letter “i” replaced by other symbols) were answered "
         "differently:<div class='mono'>Agent A → help link " + pill("self", "self-service") + "</div>"
         "<div class='mono'>Agent B → move to private messages " + pill("staff", "staff") + "</div>"
         "<p>No model that reads only the request can separate such cases.</p>")
    card("Limitations",
         "<b>Data vs a university helpdesk:</b> (1) consumers writing to one company, not staff and students; "
         "(2) the staff label often records a move to private messages, which a private ticket does not need; "
         "(3) Apple agents cannot act on a device from a tweet, while technicians can; (4) tweets have no "
         "screenshots or system details.<br><b>Method:</b> labels record the first reply, not the final "
         "resolution; the gold set is small (CI about 9 points wide); the gate matches fixed words; the audit "
         "messages were generated by a language model.")
    card("Future work",
         "Train on labels from final resolutions, such as closed helpdesk tickets. Test on real institutional "
         "tickets in Arabic and English. Replace the word-based gate with a trained threat detector. Compare "
         "M3 with a fine-tuned transformer. Test whether ticket screenshots, read by an image model, improve "
         "the decision.")


LIVE_EXAMPLES = {
    "Apple TV remote (self-service)": (ROUTED[2][0], "self-service"),
    "Keyboard “i” bug (self-service)": ("can you please fix this “ i “problem", "self-service"),
    "Battery heats up (staff)": ("there is some serius battery problem in ios11!! it heats up d battery as well !!", "staff"),
    "Update wiped music (staff)": ("thanks @AppleSupport your updated wiped my music away.", "staff"),
    "App Store won't open (model error)": ("hey my app store wont open plz fix", "staff"),
    "Scam email (gate)": (ROUTED[0][0], "staff"),
    "Type your own": ("", None),
}


def why_html(feats, p):
    pos = [f for f in feats if f[1] > 0][:5]
    neg = [f for f in feats if f[1] < 0][:5]
    mx = max([abs(c) for _, c in feats] + [0.01])

    def rows(items, col):
        if not items:
            return '<div class="note">none</div>'
        out = ""
        for w, c in items:
            w = "@mention" if w == "user" else w
            out += (f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0">'
                    f'<span class="tok" style="min-width:120px">{H.escape(w)}</span>'
                    f'<div style="height:10px;width:{int(140 * abs(c) / mx)}px;background:{col};border-radius:3px"></div>'
                    f'<span style="font-size:.85rem;color:{MUT}">{c:+.2f}</span></div>')
        return out
    return ('<div style="display:flex;gap:28px;flex-wrap:wrap">'
            f'<div><b style="color:{SELF}">Pushed toward self-service</b>{rows(pos, SELF)}</div>'
            f'<div><b style="color:{STAFF}">Pushed toward staff</b>{rows(neg, STAFF)}</div></div>'
            f'<p class="note">Each number is the word\'s TF-IDF score × its trained M3 weight. They add up, with '
            f'the starting point, to p(x) = {p:.3f}.</p>')


def page_live():
    st.header("▶ Live demo: the full pipeline")
    st.caption("Pick a real test request (its first-reply label is shown) or type your own, then run it "
               "through the three stages.")
    ex = st.selectbox("Example", list(LIVE_EXAMPLES), key="lv_ex")
    default, truth = LIVE_EXAMPLES[ex]
    raw = st.text_area("Support request", default, key=f"lv_{ex}", height=80)
    tau = st.slider("Threshold τ (τ* = 0.96 from the paper)", 0.50, 0.99, TAU_STAR, 0.01, key="lv_tau")
    run = st.button("Run pipeline ▶", type="primary")
    flow_ph, log_ph = st.empty(), st.empty()
    flow_ph.markdown(flow_html(), unsafe_allow_html=True)
    if not run:
        log_ph.markdown('<div class="log">Press “Run pipeline”.</div>', unsafe_allow_html=True)
        return
    if not raw.strip():
        st.warning("Type a request first.")
        return
    log = []

    def step(active, line, kind="on", wait=0.5):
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
        if truth:
            card("First-reply label", f"The agent's reply was {pill('staff', truth)}. Threats always go to staff.")
        return
    step("gate", "🛡️ Gate: no threat words → passes to classifier")
    p, feats, _, _ = score(raw)
    step("clf", f"🧠 M3 gives p(x) = <b>{p:.3f}</b>: the chance this request is self-serviceable")
    sent_self = p >= tau
    if sent_self:
        step("dec", f"⚖️ {p:.3f} ≥ τ = {tau:.2f}: confident enough")
        step("self", "📘 <b>Self-service guidance sent to requester</b>", "selfon", 0)
    else:
        step("dec", f"⚖️ {p:.3f} < τ = {tau:.2f}: not confident enough")
        step("staff", "👨‍💻 <b>Stays with IT staff</b>, as today", "staffon", 0)

    st.subheader("Why")
    md(why_html(feats, p))
    plain = "self-service" if p >= 0.5 else "staff"
    final = "self-service" if sent_self else "staff"
    rows = (f'<tr><td>Plain classifier (p ≥ 0.50)</td><td>{pill("self" if plain == "self-service" else "staff", plain)}</td></tr>'
            f'<tr class="hl"><td>Selective decision (p ≥ τ = {tau:.2f})</td><td>{pill("self" if sent_self else "staff", final)}</td></tr>')
    if truth:
        rows += f'<tr><td>Agent\'s first reply</td><td>{pill("self" if truth == "self-service" else "staff", truth)}</td></tr>'
    md(f'<table class="t2"><tr><th>Decision</th><th>Route</th></tr>{rows}</table>')
    if truth:
        if plain != truth and final == truth:
            note = "The plain classifier would be wrong; the threshold caught it by sending the request to staff."
        elif plain == truth and final != truth:
            note = ("The plain classifier was right, but M3 was not confident enough for this τ, so the request "
                    "stays with staff: safe, but no staff time saved. Lower τ to see it go to self-service.")
        elif final == truth:
            note = "The selective decision matches what the agent did."
        else:
            note = "The selective decision differs from what the agent did."
        md(f'<p class="note">{note}</p>')


PAGES = dict(zip(STEPS, [page_overview, page_data, page_preprocess, page_labels, page_gate,
                         page_classifier, page_threshold, page_results, page_live]))
PAGES[st.session_state.step]()

st.write("")
c1, _, c2 = st.columns([1, 4, 1])
c1.button("← Previous", on_click=move, args=(-1,), width="stretch")
c2.button("Next →", on_click=move, args=(1,), width="stretch", type="primary")

md(f'''<div class="ftr">
<div><b>{INFO["university"]}</b> · {INFO["department"]} · {INFO["program"]}</div>
<div>{INFO["course"]}: {INFO["course_title"]} · Instructor: {INFO["instructor"]}</div>
<div>{NAMES}</div>
</div>''')
