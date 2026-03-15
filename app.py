"""
app.py — Textify · Final Streamlit Interface
Run with: streamlit run app.py
"""

import streamlit as st # type: ignore
import os
import time
import tempfile
import numpy as np
from pathlib import Path

st.set_page_config(
    page_title="Textify",
    page_icon="T",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
:root {
    --bg:#07070d;--surface:#0f0f1a;--surface2:#161624;--border:#1f1f35;--border2:#2a2a45;
    --accent:#7c5cfc;--accent2:#fc5c8a;--accent3:#5cfcb4;--accent4:#fcb45c;
    --text:#e8e8f0;--text2:#9090b0;--success:#5cfc8a;--warn:#fcda5c;--error:#fc5c5c;
}
*,*::before,*::after{box-sizing:border-box;}
html,body,[class*="css"]{font-family:'Space Grotesk',sans-serif!important;background:var(--bg)!important;color:var(--text)!important;}
h1,h2,h3,h4{font-family:'JetBrains Mono',monospace!important;letter-spacing:-0.02em;}
.block-container{padding:2rem 3rem!important;max-width:1400px;}
::-webkit-scrollbar{width:4px;}::-webkit-scrollbar-track{background:var(--bg);}::-webkit-scrollbar-thumb{background:var(--border2);border-radius:2px;}
.hero{padding:2.5rem 0 2rem;border-bottom:1px solid var(--border);margin-bottom:2.5rem;position:relative;overflow:hidden;}
.hero::before{content:'';position:absolute;top:-60px;right:-80px;width:400px;height:400px;background:radial-gradient(circle,rgba(124,92,252,0.12) 0%,transparent 70%);pointer-events:none;}
.hero-eyebrow{font-family:'JetBrains Mono',monospace;font-size:11px;font-weight:600;letter-spacing:0.15em;color:var(--accent);text-transform:uppercase;margin-bottom:0.8rem;}
.hero-title{font-family:'JetBrains Mono',monospace;font-size:2.4rem;font-weight:700;line-height:1.1;background:linear-gradient(135deg,#e8e8f0 30%,#7c5cfc 70%,#fc5c8a 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:0.6rem;}
.hero-sub{color:var(--text2);font-size:15px;line-height:1.6;max-width:600px;}
.steps{display:flex;align-items:stretch;gap:0;margin-bottom:2.5rem;border:1px solid var(--border);border-radius:10px;overflow:hidden;}
.step{flex:1;display:flex;align-items:center;gap:10px;padding:12px 20px;font-family:'JetBrains Mono',monospace;font-size:11px;font-weight:600;color:var(--text2);background:var(--surface);border-right:1px solid var(--border);text-transform:uppercase;letter-spacing:0.05em;transition:all 0.2s;}
.step:last-child{border-right:none;}.step.active{color:white;background:rgba(124,92,252,0.18);}.step.active .step-num{background:var(--accent);color:white;}
.step.done{color:var(--success);background:rgba(92,252,138,0.05);}.step.done .step-num{background:rgba(92,252,138,0.2);color:var(--success);}
.step-num{width:22px;height:22px;border-radius:50%;flex-shrink:0;display:flex;align-items:center;justify-content:center;font-size:11px;background:rgba(255,255,255,0.07);transition:all 0.2s;}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1.4rem;margin-bottom:1rem;}
.card-accent{border-left:3px solid var(--accent);}.card-success{border-left:3px solid var(--success);}.card-warn{border-left:3px solid var(--warn);}.card-error{border-left:3px solid var(--error);}
.mode-card{background:var(--surface);border:2px solid var(--border);border-radius:14px;padding:1.6rem;height:100%;transition:all 0.2s;}
.mode-card.selected{border-color:var(--accent);background:rgba(124,92,252,0.08);box-shadow:0 0 0 1px rgba(124,92,252,0.2),0 8px 32px rgba(124,92,252,0.1);}
.voice-card{background:var(--surface2);border:1.5px solid var(--border);border-radius:10px;padding:12px 14px;margin-bottom:0;transition:all 0.15s;}
.voice-card.selected{border-color:var(--accent);background:rgba(124,92,252,0.1);}
.v-icon{font-size:1.4rem;margin-bottom:5px;}.v-name{font-family:'JetBrains Mono',monospace;font-size:13px;font-weight:600;}.v-meta{font-size:11px;color:var(--text2);margin-top:2px;}
.sample-card{background:var(--surface2);border:1.5px solid var(--border);border-radius:10px;padding:12px 14px;transition:all 0.15s;}
.sample-card.selected{border-color:var(--accent2);background:rgba(252,92,138,0.08);}
.sc-icon{font-size:1.4rem;margin-bottom:4px;}.sc-name{font-family:'JetBrains Mono',monospace;font-size:12px;font-weight:600;}.sc-meta{font-size:11px;color:var(--text2);margin-top:2px;}
.badge{display:inline-block;padding:2px 9px;border-radius:20px;font-size:10px;font-family:'JetBrains Mono',monospace;font-weight:600;letter-spacing:0.05em;}
.badge-green{background:rgba(92,252,138,0.12);color:#5cfc8a;border:1px solid rgba(92,252,138,0.25);}
.badge-purple{background:rgba(124,92,252,0.12);color:#a080ff;border:1px solid rgba(124,92,252,0.25);}
.badge-pink{background:rgba(252,92,138,0.12);color:#fc7caa;border:1px solid rgba(252,92,138,0.25);}
.badge-orange{background:rgba(252,180,92,0.12);color:#fcb45c;border:1px solid rgba(252,180,92,0.25);}
.stButton>button{background:var(--accent)!important;color:white!important;border:none!important;border-radius:8px!important;font-family:'JetBrains Mono',monospace!important;font-size:12px!important;font-weight:600!important;letter-spacing:0.03em!important;padding:0.55rem 1.4rem!important;transition:all 0.2s!important;}
.stButton>button:hover{background:#9070ff!important;transform:translateY(-1px)!important;box-shadow:0 6px 24px rgba(124,92,252,0.35)!important;}
.stTextArea textarea,.stTextInput input{background:var(--surface2)!important;border:1px solid var(--border)!important;color:var(--text)!important;border-radius:8px!important;font-family:'Space Grotesk',sans-serif!important;}
[data-baseweb="select"]>div{background:var(--surface2)!important;border-color:var(--border)!important;border-radius:8px!important;}
[data-testid="stFileUploader"]{background:var(--surface2)!important;border:2px dashed var(--border2)!important;border-radius:10px!important;}
.stTabs [data-baseweb="tab-list"]{background:var(--surface)!important;border-radius:10px;gap:4px;padding:5px;border:1px solid var(--border);}
.stTabs [data-baseweb="tab"]{background:transparent!important;color:var(--text2)!important;border-radius:7px!important;font-family:'JetBrains Mono',monospace!important;font-size:11px!important;font-weight:600!important;letter-spacing:0.05em!important;padding:6px 16px!important;}
.stTabs [aria-selected="true"]{background:var(--accent)!important;color:white!important;}
hr{border-color:var(--border)!important;margin:1.5rem 0!important;}
code{background:var(--surface2)!important;color:var(--accent3)!important;padding:2px 6px;border-radius:4px;font-family:'JetBrains Mono',monospace!important;font-size:12px!important;}
.stExpander{border:1px solid var(--border)!important;border-radius:10px!important;background:var(--surface)!important;}
[data-testid="stAudio"]{background:var(--surface2)!important;border-radius:8px!important;padding:8px!important;}
.output-panel{background:var(--surface);border:1px solid var(--border);border-left:3px solid var(--success);border-radius:12px;padding:1.5rem;margin-top:1.5rem;}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;}
.dot-green{background:var(--success);box-shadow:0 0 6px var(--success);}.dot-yellow{background:var(--warn);}.dot-red{background:var(--error);}
.stat-box{background:var(--surface2);border:1px solid var(--border);border-radius:8px;padding:10px 14px;text-align:center;}
.stat-val{font-family:'JetBrains Mono',monospace;font-size:18px;font-weight:600;color:var(--accent3);}.stat-lbl{font-size:11px;color:var(--text2);margin-top:2px;}
</style>
""", unsafe_allow_html=True)

from input_handler import load_input
from text_adapter import adapt_text, STYLE_MODEL_PARAMS
from models.model_manager import ModelManager, KOKORO_VOICES

DEMO_VOICES = {
    "arnold": {
        "icon": "", "name": "Arnold Schwarzenegger",
        "desc": "EN-US Male · Deep, iconic",
        "file": "samples/Arnold_Schwarzenegger.wav",
    },
    "morgan": {
        "icon": "", "name": "Morgan Freeman",
        "desc": "EN-US Male · Warm, narrator",
        "file": "samples/Morgan_Freeman.wav",
    },
    "attenborough": {
        "icon": "", "name": "D. Attenborough",
        "desc": "EN-GB Male · Authoritative",
        "file": "samples/David_Attenborough.wav",
    },
    "eastwood": {
        "icon": "", "name": "Clint Eastwood",
        "desc": "EN-US Male · Dirty Harry · Make my day",
        "file": "samples/Clint_Eastwood.wav",
    },
    "james_earl": {
        "icon": "", "name": "James Earl Jones",
        "desc": "EN-US Male · Voice of Darth Vader",
        "file": "samples/James_Earl_Jones.wav",
    },
}

_defaults = {
    "mm":              None,
    "output_audio":    None,
    "gen_time":        None,
    "voice_mode":      None,
    "cloning_model":   None,
    "ref_audio_path":  None,
    "ref_audio_name":  None,
    "kokoro_voice":    "af_heart",
    "adapted_text":    None,
    "_last_style":     None,
    "_auto_exag":      0.5,
    "_auto_cfg":       0.5,
    "last_word_count": 0,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

if st.session_state.mm is None:
    st.session_state.mm = ModelManager()

mm = st.session_state.mm
s  = st.session_state

tab_synth, tab_compare, tab_about = st.tabs(
    ["SYNTHESIZE", "MODEL COMPARISON", "ABOUT"]
)

# ══════════════════════════════════════════════════════════════════════════════
with tab_synth:
    st.markdown("""
    <div class='hero'>
        <div class='hero-eyebrow'>DHBW Ravensburg · TTS Pipeline · 2026</div>
        <div class='hero-title'>Textify</div>
        <div class='hero-sub'>Text-to-Speech pipeline with voice cloning. Load a text or PDF, pick a voice, generate high-quality audio.</div>
    </div>
    """, unsafe_allow_html=True)

    step1_done = s.voice_mode is not None
    step2_done = step1_done and (
        (s.voice_mode == "standard" and s.cloning_model == "kokoro") or
        (s.voice_mode in ("demo", "upload") and s.cloning_model is not None and s.ref_audio_path is not None)
    )

    def _sc(n):
        if n == 1: return "active" if not step1_done else "done"
        if n == 2: return ("active" if step1_done and not step2_done else ("done" if step2_done else ""))
        return "active" if step2_done else ""

    st.markdown(f"""
    <div class='steps'>
        <div class='step {_sc(1)}'><div class='step-num'>{"done" if step1_done else "1"}</div> Voice Source</div>
        <div class='step {_sc(2)}'><div class='step-num'>{"done" if step2_done else "2"}</div> Model &amp; Reference</div>
        <div class='step {_sc(3)}'><div class='step-num'>3</div> Text &amp; Generate</div>
    </div>
    """, unsafe_allow_html=True)

    # STEP 1
    with st.expander("**STEP 1 — Voice source**", expanded=not step1_done):
        st.markdown("<p style='color:var(--text2);font-size:14px;margin-bottom:1.4rem;'>How do you want to provide the speaker voice?</p>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            sel = s.voice_mode == "standard"
            sel_class = "selected" if sel else ""
            st.markdown(f"""<div class='mode-card {sel_class}'>
                <div style='font-family:JetBrains Mono;font-size:.95rem;font-weight:700;margin-bottom:.4rem;'>Preset voices</div>
                <div style='font-size:13px;color:var(--text2);line-height:1.6;margin-bottom:.9rem;'>Choose from Kokoro built-in voices. No reference file needed. Fastest generation.</div>
                <span class='badge badge-green'>Kokoro · Standard TTS</span>
            </div>""", unsafe_allow_html=True)
            if st.button("Use preset voice", key="btn_std", use_container_width=True):
                s.voice_mode = "standard"; s.cloning_model = "kokoro"; s.ref_audio_path = None; st.rerun()

        with c2:
            sel = s.voice_mode == "demo"
            sel_class = "selected" if sel else ""
            st.markdown(f"""<div class='mode-card {sel_class}'>
                <div style='font-family:JetBrains Mono;font-size:.95rem;font-weight:700;margin-bottom:.4rem;'>Demo voices</div>
                <div style='font-size:13px;color:var(--text2);line-height:1.6;margin-bottom:.9rem;'>Use a pre-loaded reference sample to try voice cloning without uploading anything.</div>
                <span class='badge badge-purple'>Chatterbox · Voice Cloning</span>
            </div>""", unsafe_allow_html=True)
            if st.button("Use demo voice", key="btn_demo", use_container_width=True):
                s.voice_mode = "demo"; s.cloning_model = "chatterbox"; s.ref_audio_path = None; st.rerun()

        with c3:
            sel = s.voice_mode == "upload"
            sel_class = "selected" if sel else ""
            st.markdown(f"""<div class='mode-card {sel_class}'>
                <div style='font-family:JetBrains Mono;font-size:.95rem;font-weight:700;margin-bottom:.4rem;'>Upload your own</div>
                <div style='font-size:13px;color:var(--text2);line-height:1.6;margin-bottom:.9rem;'>Upload 5-30 seconds of any voice. The model speaks your text in that voice.</div>
                <span class='badge badge-purple'>Chatterbox · Voice Cloning</span>
            </div>""", unsafe_allow_html=True)
            if st.button("Upload a voice", key="btn_upload", use_container_width=True):
                s.voice_mode = "upload"; s.cloning_model = "chatterbox"; s.ref_audio_path = None; st.rerun()

    # STEP 2
    if step1_done:
        with st.expander("**STEP 2 — Model & reference audio**", expanded=not step2_done):

            if s.voice_mode == "standard":
                st.markdown("""<div class='card card-success' style='margin-bottom:1.2rem;'>
                    <b style='font-family:JetBrains Mono;font-size:13px;'>Kokoro-82M — Standard TTS (auto-selected)</b>
                    <p style='font-size:13px;color:var(--text2);margin:.4rem 0 0;'>82M parameters · #1 TTS Arena · No reference audio needed.</p></div>""", unsafe_allow_html=True)
                st.markdown("<p style='font-size:13px;font-weight:600;margin-bottom:.3rem;'>Choose preset voice:</p>", unsafe_allow_html=True)
                VOICES = {
                    "af_heart":  ("",  "Heart",   "EN-US Female", "warm, expressive"),
                    "af_bella":  ("",  "Bella",   "EN-US Female", "bright, clear"),
                    "af_sarah":  ("",  "Sarah",   "EN-US Female", "energetic"),
                    "am_adam":   ("", "Adam",    "EN-US Male",   "deep, confident"),
                    "am_michael":("",  "Michael", "EN-US Male",   "neutral, clean"),
                    "bf_emma":   ("", "Emma",   "EN-GB Female", "refined, calm"),
                    "bm_george": ("",  "George",  "EN-GB Male",   "authoritative"),
                    "bm_lewis":  ("",  "Lewis",   "EN-GB Male",   "measured, deep"),
                }
                cols = st.columns(4)
                for i, (vid, (icon, name, lang, tone)) in enumerate(VOICES.items()):
                    with cols[i % 4]:
                        is_sel = s.kokoro_voice == vid
                        vc_class = "selected" if is_sel else ""
                        st.markdown(f"""<div class='voice-card {vc_class}'>
                            <div class='v-name'>{name}</div>
                            <div class='v-meta'>{lang}</div><div class='v-meta'>{tone}</div>
                        </div>""", unsafe_allow_html=True)
                        if st.button("Select", key=f"vk_{vid}", use_container_width=True):
                            s.kokoro_voice = vid; st.rerun()
                st.markdown(f"<p style='color:var(--text2);font-size:12px;margin-top:.8rem;'>Selected: <b style='color:var(--accent3);'>{VOICES.get(s.kokoro_voice, ('','?','',''))[1]}</b></p>", unsafe_allow_html=True)

            elif s.voice_mode == "demo":
                st.markdown("<p style='color:var(--text2);font-size:14px;margin-bottom:1rem;'>Select a pre-loaded reference voice:</p>", unsafe_allow_html=True)
                available = {k: v for k, v in DEMO_VOICES.items() if os.path.exists(v["file"])}
                if not available:
                    st.markdown("""<div class='card card-warn'><b>No demo voice files found in <code>samples/</code></b>
                        <p style='font-size:13px;color:var(--text2);margin:.4rem 0 0;'>Add WAV files to <code>samples/</code> and update <code>DEMO_VOICES</code> in app.py.</p></div>""", unsafe_allow_html=True)
                else:
                    cols = st.columns(min(len(available), 4))
                    for i, (kid, v) in enumerate(available.items()):
                        with cols[i % 4]:
                            is_sel = s.ref_audio_path == v["file"]
                            sc_class = "selected" if is_sel else ""
                            st.markdown(f"""<div class='sample-card {sc_class}'>
                                <div class='sc-name'>{v["name"]}</div>
                                <div class='sc-meta'>{v["desc"]}</div>
                            </div>""", unsafe_allow_html=True)
                            if st.button("Select", key=f"demo_{kid}", use_container_width=True):
                                s.ref_audio_path = v["file"]; s.ref_audio_name = v["name"]; st.rerun()
                if s.ref_audio_path and os.path.exists(s.ref_audio_path):
                    st.markdown(f"<p style='color:var(--text2);font-size:12px;margin-top:.8rem;'>Selected: <b style='color:var(--accent3);'>{s.ref_audio_name}</b></p>", unsafe_allow_html=True)
                    st.audio(s.ref_audio_path)

            elif s.voice_mode == "upload":
                cl, cr = st.columns([1.3, 0.7])
                with cl:
                    st.markdown("<p style='font-size:13px;font-weight:600;margin-bottom:.4rem;'>Upload reference audio</p>", unsafe_allow_html=True)
                    st.markdown("<p style='font-size:12px;color:var(--text2);margin-bottom:.8rem;'>WAV / MP3 / M4A · 5–30 seconds · clear speech · no background noise</p>", unsafe_allow_html=True)
                    ref_file = st.file_uploader("ref_audio_up", type=["wav","mp3","m4a","ogg"], label_visibility="collapsed")
                    if ref_file:
                        file_ref_key = f"ref_{ref_file.name}_{ref_file.size}"
                        if file_ref_key not in st.session_state:
                            suffix = Path(ref_file.name).suffix
                            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                            tmp.write(ref_file.read()); tmp.flush()
                            st.session_state[file_ref_key] = tmp.name
                            s.ref_audio_path = tmp.name
                            s.ref_audio_name = ref_file.name
                            st.rerun()
                        else:
                            s.ref_audio_path = st.session_state[file_ref_key]
                            s.ref_audio_name = ref_file.name
                        st.audio(s.ref_audio_path)
                        st.markdown(f"<p style='font-size:12px;color:var(--success);'>done {ref_file.name}</p>", unsafe_allow_html=True)
                with cr:
                    st.markdown("""<div class='card' style='margin-top:0;'>
                        <p style='font-family:JetBrains Mono;font-size:11px;font-weight:600;color:var(--text2);letter-spacing:.08em;margin-bottom:.7rem;'>TIPS</p>
                        <p style='font-size:12px;color:var(--text2);line-height:2.0;'>
                        10–30 seconds ideal<br>No background noise<br>Normal speaking pace<br>WAV 44.1 kHz preferred<br>No music or reverb
                        </p></div>""", unsafe_allow_html=True)
                st.markdown("""<div class='card card-success' style='margin-top:1rem;padding:.8rem 1rem;font-size:13px;'>
                    <b style='font-family:JetBrains Mono;'>Chatterbox — Voice Cloning (auto-selected)</b>
                    <p style='font-size:12px;color:var(--text2);margin:.3rem 0 0;'>Best EN quality · zero-shot voice cloning · MIT license</p>
                </div>""", unsafe_allow_html=True)

    # STEP 3
    if step2_done:
        with st.expander("**STEP 3 — Text & Generate**", expanded=True):
            model = s.cloning_model
            col_left, col_right = st.columns([1.5, 1])

            with col_left:
                st.markdown("<p style='font-size:13px;font-weight:600;margin-bottom:.5rem;'>Input text</p>", unsafe_allow_html=True)
                t_type, t_file = st.tabs(["TYPE", "FILE / PDF"])
                raw_text = ""
                with t_type:
                    raw_text = st.text_area("text_in", placeholder="Paste or type your text here...", height=200, label_visibility="collapsed")
                with t_file:
                    uploaded = st.file_uploader("file_in", type=["txt","pdf"], label_visibility="collapsed")
                    if uploaded:
                        file_key = f"extracted_{uploaded.name}_{uploaded.size}"
                        if file_key not in st.session_state:
                            with st.spinner("Extracting text..."):
                                if uploaded.type == "application/pdf":
                                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                                        tmp.write(uploaded.read()); tmp_path = tmp.name
                                    result = load_input(tmp_path)
                                    st.session_state[file_key] = result[0] if isinstance(result, tuple) else result
                                else:
                                    st.session_state[file_key] = uploaded.read().decode("utf-8", errors="ignore")
                        raw_text = st.session_state[file_key]
                        st.markdown(f"<p style='font-size:12px;color:var(--success);'>done {len(raw_text.split())} words extracted from {uploaded.name}</p>", unsafe_allow_html=True)
                        with st.expander("Preview"):
                            st.text(raw_text[:800] + ("..." if len(raw_text) > 800 else ""))

                st.markdown("---")
                speech_style = "lecture"
                if model == "chatterbox":
                    speech_style = st.selectbox("Output style", ["lecture","podcast","audiobook","news","calm"],
                        format_func=lambda x: {"lecture":"Lecture","podcast":"Podcast","audiobook":"Audiobook","news":"News","calm":"Calm"}[x])
                    if speech_style != s._last_style:
                        p = STYLE_MODEL_PARAMS.get(speech_style, {})
                        s._auto_exag = p.get("exaggeration", 0.5)
                        s._auto_cfg  = p.get("cfg_weight",   0.5)
                        s._last_style = speech_style
                language = "en"

                if raw_text and raw_text.strip():
                    if st.button("Preview adapted text"):
                        s.adapted_text = adapt_text(raw_text, language=language, style=speech_style)
                    if s.adapted_text:
                        with st.expander("Adapted text — edit if needed", expanded=True):
                            s.adapted_text = st.text_area("adapted_ed", value=s.adapted_text, height=140, label_visibility="collapsed")

            with col_right:
                st.markdown("<p style='font-size:13px;font-weight:600;margin-bottom:.5rem;'>Parameters</p>", unsafe_allow_html=True)
                speed = 1.0
                if model == "chatterbox":
                    st.caption(f"Auto-tuned for **{speech_style}**")
                    exaggeration = st.slider("Emotion exaggeration", 0.0, 2.0, float(s._auto_exag), 0.05, help="0=monotone · 1=natural · 2=very expressive")
                    cfg_weight   = st.slider("CFG weight (voice adherence)", 0.1, 1.0, float(s._auto_cfg), 0.05, help="Higher = more similar to reference")
                elif model == "kokoro":
                    speed = st.slider("Speed", 0.5, 1.5, 0.92, 0.02)

                st.markdown("---")
                if not mm.is_loaded(model):
                    st.markdown(f"<div class='card card-warn' style='padding:.8rem 1rem;font-size:13px;'>! <b>{model}</b> not loaded</div>", unsafe_allow_html=True)
                    if st.button("Load model", use_container_width=True):
                        with st.spinner(f"Loading {model}…"):
                            ok, msg = mm.load_model(model)
                        (st.success if ok else st.error)(msg)
                        st.rerun()
                else:
                    st.markdown(f"<div class='card card-success' style='padding:.7rem 1rem;font-size:13px;'><span class='dot dot-green'></span><b>{model}</b> ready</div>", unsafe_allow_html=True)

                final_text = s.adapted_text if s.adapted_text else raw_text
                can_go = bool(final_text and final_text.strip()) and mm.is_loaded(model)
                if model == "chatterbox":
                    can_go = can_go and bool(s.ref_audio_path)

                if can_go:
                    if st.button("SYNTHESIZE", use_container_width=True):
                        text_to_use = adapt_text(final_text, language=language, style=speech_style)
                        os.makedirs("output", exist_ok=True)
                        out_path = f"output/output_{model}_{int(time.time())}.wav"
                        params = {}
                        if model == "chatterbox":
                            params = {"exaggeration": exaggeration, "cfg_weight": cfg_weight}
                        elif model == "kokoro":
                            params = {"voice": s.kokoro_voice, "speed": speed}
                        with st.spinner("Synthesizing…"):
                            t0 = time.time()
                            audio_path, error = mm.synthesize(
                                model_name=model, text=text_to_use, output_path=out_path,
                                ref_audio_path=s.ref_audio_path, **params,
                            )
                            elapsed = time.time() - t0
                        if error:
                            st.error(f"Synthesis failed: {error}")
                        else:
                            s.output_audio = audio_path
                            s.gen_time = elapsed
                            s.last_word_count = len(text_to_use.split())
                else:
                    missing = []
                    if not (final_text and final_text.strip()): missing.append("text")
                    if model == "chatterbox" and not s.ref_audio_path: missing.append("reference audio")
                    if not mm.is_loaded(model): missing.append("load model first")
                    if missing:
                        st.markdown(f"<p style='font-size:12px;color:var(--text2);margin-top:.5rem;'>Waiting for: {', '.join(missing)}</p>", unsafe_allow_html=True)

    # Output panel
    if s.output_audio and os.path.exists(s.output_audio):
        st.markdown("<div class='output-panel'>", unsafe_allow_html=True)
        st.markdown("**OUTPUT**")
        st.audio(s.output_audio)
        t = s.gen_time or 0
        sz = os.path.getsize(s.output_audio) / 1024
        oc1, oc2, oc3, oc4 = st.columns(4)
        with oc1: st.markdown(f"<div class='stat-box'><div class='stat-val'>{t:.1f}s</div><div class='stat-lbl'>generation</div></div>", unsafe_allow_html=True)
        with oc2: st.markdown(f"<div class='stat-box'><div class='stat-val'>{s.last_word_count}</div><div class='stat-lbl'>words</div></div>", unsafe_allow_html=True)
        with oc3: st.markdown(f"<div class='stat-box'><div class='stat-val'>{sz:.0f} KB</div><div class='stat-lbl'>file size</div></div>", unsafe_allow_html=True)
        with oc4: st.markdown(f"<div class='stat-box'><div class='stat-val' style='font-size:13px;'>{s.cloning_model}</div><div class='stat-lbl'>model</div></div>", unsafe_allow_html=True)
        st.markdown("<div style='margin-top:1rem;'>", unsafe_allow_html=True)
        with open(s.output_audio, "rb") as f:
            st.download_button("Download WAV", f, file_name=f"textify_{s.cloning_model}_{int(time.time())}.wav", mime="audio/wav")
        st.markdown("</div></div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
with tab_compare:
    st.markdown("### MODEL COMPARISON")
    st.markdown("<p style='color:var(--text2);font-size:14px;margin-bottom:1.8rem;'>Qualitative evaluation of open-source TTS models. Ratings based on listening tests.</p>", unsafe_allow_html=True)
    st.markdown("""
    <table style='width:100%;border-collapse:collapse;font-size:13px;'>
    <thead><tr style='border-bottom:2px solid #1f1f35;font-family:JetBrains Mono;font-size:11px;color:var(--text2);letter-spacing:.06em;'>
        <th style='padding:12px 10px;text-align:left;'>Model</th>
        <th style='padding:12px 10px;text-align:center;'>Role</th>
        <th style='padding:12px 10px;text-align:center;'>EN Quality</th>
        <th style='padding:12px 10px;text-align:center;'>DE Quality</th>
        <th style='padding:12px 10px;text-align:center;'>Voice Cloning</th>
        <th style='padding:12px 10px;text-align:center;'>RAM</th>
        <th style='padding:12px 10px;text-align:center;'>License</th>
        <th style='padding:12px 10px;text-align:left;'>Status</th>
    </tr></thead>
    <tbody>
    <tr style='border-bottom:1px solid #1f1f35;'>
        <td style='padding:11px 10px;font-family:JetBrains Mono;font-weight:700;'>Kokoro-82M</td>
        <td style='padding:11px 10px;text-align:center;'><span class='badge badge-green'>STANDARD</span></td>
        <td style='padding:11px 10px;text-align:center;color:#fcb45c;'>★★★★★</td>
        <td style='padding:11px 10px;text-align:center;color:var(--text2);'>—</td>
        <td style='padding:11px 10px;text-align:center;'>no Presets only</td>
        <td style='padding:11px 10px;text-align:center;'>~300 MB</td>
        <td style='padding:11px 10px;text-align:center;'>Apache 2.0</td>
        <td style='padding:11px 10px;'><span class='dot dot-green'></span>Active</td>
    </tr>
    <tr style='border-bottom:1px solid #1f1f35;'>
        <td style='padding:11px 10px;font-family:JetBrains Mono;font-weight:700;'>Chatterbox</td>
        <td style='padding:11px 10px;text-align:center;'><span class='badge badge-purple'>CLONING A</span></td>
        <td style='padding:11px 10px;text-align:center;color:#fcb45c;'>★★★★★</td>
        <td style='padding:11px 10px;text-align:center;color:#fcb45c;'>★★★☆☆</td>
        <td style='padding:11px 10px;text-align:center;'>yes 5s zero-shot</td>
        <td style='padding:11px 10px;text-align:center;'>~2 GB</td>
        <td style='padding:11px 10px;text-align:center;'>MIT</td>
        <td style='padding:11px 10px;'><span class='dot dot-green'></span>Active · <b>selected</b></td>
    </tr>
    <tr style='border-bottom:1px solid #1f1f35;'>
        <td style='padding:11px 10px;font-family:JetBrains Mono;font-weight:700;'>F5-TTS</td>
        <td style='padding:11px 10px;text-align:center;'><span class='badge badge-orange'>CLONING B</span></td>
        <td style='padding:11px 10px;text-align:center;color:#fcb45c;'>★★★★★</td>
        <td style='padding:11px 10px;text-align:center;color:#fcb45c;'>★★★☆☆</td>
        <td style='padding:11px 10px;text-align:center;'>yes ~10s ref</td>
        <td style='padding:11px 10px;text-align:center;'>~1.5 GB</td>
        <td style='padding:11px 10px;text-align:center;'>Apache 2.0</td>
        <td style='padding:11px 10px;'><span class='dot dot-yellow'></span>Not on 8 GB</td>
    </tr>
    <tr>
        <td style='padding:11px 10px;font-family:JetBrains Mono;font-weight:700;'>XTTS-v2</td>
        <td style='padding:11px 10px;text-align:center;'><span class='badge badge-pink'>CLONING C</span></td>
        <td style='padding:11px 10px;text-align:center;color:#fcb45c;'>★★★★☆</td>
        <td style='padding:11px 10px;text-align:center;color:#fcb45c;'>★★★★☆</td>
        <td style='padding:11px 10px;text-align:center;'>yes 6s zero-shot</td>
        <td style='padding:11px 10px;text-align:center;'>~1.8 GB</td>
        <td style='padding:11px 10px;text-align:center;'>CPML</td>
        <td style='padding:11px 10px;'><span class='dot dot-yellow'></span>Unmaintained</td>
    </tr>
    </tbody></table>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""<div class='card card-accent'>
        <b style='font-family:JetBrains Mono;font-size:12px;letter-spacing:.05em;'>RESEARCH RATIONALE</b>
        <p style='font-size:13px;color:#a0a0c0;margin:.7rem 0 0;line-height:1.9;'>
        The pipeline separates two use cases:
        <b>(1) Standard narration</b> — Kokoro-82M delivers the best speed/quality ratio (currently #1 on TTS Arena).
        <b>(2) Voice cloning</b> — Chatterbox is selected after qualitative comparison with XTTS-v2, supported by a listening study with 23 participants in which Chatterbox was rated as more realistic in 73.9% of all judgements.
        F5-TTS could not be evaluated due to hardware constraints (8 GB M2 Air).
        Evaluation criteria: intelligibility, naturalness, and voice similarity.
        </p></div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
with tab_about:
    cl, cr = st.columns([1.3, 0.7])
    with cl:
        st.markdown("### PIPELINE ARCHITECTURE")
        st.markdown("""<div class='card'><pre style='font-family:JetBrains Mono;font-size:12px;color:#9090b0;line-height:2.0;background:none;border:none;padding:0;margin:0;'>
 PDF / TXT Input
       │
       ▼
 ┌──────────────────────────┐
 │  input_handler.py        │  pdfplumber · text extraction
 └────────────┬─────────────┘
              │
              ▼
 ┌──────────────────────────┐
 │  text_adapter.py         │  abbreviations · numbers · citations
 │  (19-step pipeline)      │  lists → prose · style template
 └────────────┬─────────────┘
              │
     ┌────────┴──────────┐
     │  Voice source?    │
     └──┬────────────────┤
       NO               YES
        │                │
        ▼                ▼
    Kokoro          Chatterbox
    preset          (voice clone)
    voices
        │                │
        └────────┬────────┘
                 ▼
           output.wav
</pre></div>""", unsafe_allow_html=True)

    with cr:
        st.markdown("### STACK")
        st.markdown("""
        <div class='card card-accent'>
            <p style='font-family:JetBrains Mono;font-size:11px;font-weight:600;color:var(--text2);letter-spacing:.08em;margin-bottom:.7rem;'>MODELS</p>
            <div style='font-size:13px;line-height:2.3;'>
                <code>kokoro</code> Standard TTS<br>
                <code>chatterbox-tts</code> Voice Cloning
            </div></div>
        <div class='card' style='margin-top:1rem;'>
            <p style='font-family:JetBrains Mono;font-size:11px;font-weight:600;color:var(--text2);letter-spacing:.08em;margin-bottom:.7rem;'>DEPLOYMENT</p>
            <div style='font-size:13px;line-height:2.3;'>
                <code>requirements.txt</code><br>
                <code>setup.sh</code> auto-setup<br>
                Apple MPS · CUDA · CPU
            </div></div>
        <div class='card' style='margin-top:1rem;'>
            <p style='font-family:JetBrains Mono;font-size:11px;font-weight:600;color:var(--text2);letter-spacing:.08em;margin-bottom:.7rem;'>QUICKSTART</p>
            <div style='font-size:12px;font-family:JetBrains Mono;color:#5cfcb4;line-height:2.4;'>
                bash setup.sh<br>
                source .venv/bin/activate<br>
                streamlit run app.py
            </div></div>
        <div class='card' style='margin-top:1rem;'>
            <p style='font-family:JetBrains Mono;font-size:11px;font-weight:600;color:var(--text2);letter-spacing:.08em;margin-bottom:.7rem;'>AUTHORS</p>
            <div style='font-size:13px;color:var(--text2);line-height:2.0;'>
                Konstantin Schumann<br>
                <span style='font-size:11px;'>DHBW Ravensburg · 2026</span>
            </div></div>
        """, unsafe_allow_html=True)
