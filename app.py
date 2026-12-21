import os
import html
import base64
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay

from src.model import Tampilan, jalankan_semua_model

st.set_page_config(
    page_title="MIZURORA — Sistem Klasifikasi Curah Hujan",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

OCEAN_CMAP = LinearSegmentedColormap.from_list(
    "mizurora_ocean",
    ["#061A30", "#0C3B63", "#0E7490", "#06B6D4", "#67E8F9"],
)


def img_to_base64(path):
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def weather_atmosphere():
    rain_parts = []
    for i in range(56):
        left = (i * 19.37 + (i % 7) * 3.1) % 100
        far = i % 3 == 0
        dur = 1.6 + (i % 6) * 0.25 if far else 0.88 + (i % 5) * 0.14
        delay = -((i * 0.39) % 3.0)
        height = 52 + (i % 4) * 16 if far else 86 + (i % 4) * 24
        opacity = 0.22 if far else 0.50
        cls = "mz-rain-far" if far else "mz-rain-near"
        rain_parts.append(
            f'<span class="{cls}" style="left:{left:.2f}%;height:{height}px;'
            f'opacity:{opacity};animation-duration:{dur:.2f}s;animation-delay:{delay:.2f}s;"></span>'
        )

    splashes = [
        (110, 95, 18, 0.0),
        (270, 102, 22, -0.7),
        (430, 92, 16, -1.4),
        (610, 100, 26, -0.3),
        (780, 94, 19, -1.1),
        (960, 104, 24, -1.8),
        (1140, 93, 18, -0.5),
        (1310, 101, 22, -1.3),
    ]
    splash_svg = "".join(
        f'<ellipse class="mz-splash" cx="{x}" cy="{y}" rx="{r}" ry="{max(2, r * 0.22):.1f}" '
        f'style="animation-delay:{d}s;" />'
        for x, y, r, d in splashes
    )

    ground_html = (
        '<div class="mz-ground" aria-hidden="true">'
        '<svg viewBox="0 0 1440 130" preserveAspectRatio="none" class="mz-ground-svg" xmlns="http://www.w3.org/2000/svg">'
        "<defs>"
        '<linearGradient id="soilBack" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#1E1916" stop-opacity="0.88"/>'
        '<stop offset="100%" stop-color="#0D0B09" stop-opacity="0.98"/>'
        "</linearGradient>"
        '<linearGradient id="soilMid" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#2B211A" stop-opacity="0.95"/>'
        '<stop offset="100%" stop-color="#140F0C" stop-opacity="1"/>'
        "</linearGradient>"
        '<linearGradient id="soilFront" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#221914" stop-opacity="1"/>'
        '<stop offset="45%" stop-color="#130E0B" stop-opacity="1"/>'
        '<stop offset="100%" stop-color="#070504" stop-opacity="1"/>'
        "</linearGradient>"
        '<linearGradient id="wetSheen" x1="0" y1="0" x2="1" y2="0">'
        '<stop offset="0%" stop-color="#22D3EE" stop-opacity="0.06"/>'
        '<stop offset="30%" stop-color="#38BDF8" stop-opacity="0.30"/>'
        '<stop offset="65%" stop-color="#67E8F9" stop-opacity="0.16"/>'
        '<stop offset="100%" stop-color="#0284C7" stop-opacity="0.05"/>'
        "</linearGradient>"
        "</defs>"
        '<path d="M0,44 C180,18 360,62 560,38 C760,14 960,54 1180,30 C1300,18 1380,32 1440,38 L1440,130 L0,130 Z" fill="url(#soilBack)"/>'
        '<path d="M0,66 C160,48 310,80 510,60 C720,40 900,82 1120,58 C1260,44 1360,66 1440,56 L1440,130 L0,130 Z" fill="url(#soilMid)"/>'
        '<path d="M0,84 C190,72 390,98 620,82 C860,66 1080,96 1280,82 C1360,76 1410,82 1440,86 L1440,130 L0,130 Z" fill="url(#soilFront)"/>'
        '<path d="M0,84 C190,72 390,98 620,82 C860,66 1080,96 1280,82 C1360,76 1410,82 1440,86" fill="none" stroke="url(#wetSheen)" stroke-width="2.5"/>'
        '<path d="M0,66 C160,48 310,80 510,60 C720,40 900,82 1120,58 C1260,44 1360,66 1440,56" fill="none" stroke="rgba(56,189,248,0.16)" stroke-width="1.5"/>'
        '<ellipse cx="265" cy="102" rx="110" ry="7" fill="rgba(14,116,144,0.22)"/>'
        '<ellipse cx="620" cy="101" rx="140" ry="8" fill="rgba(34,211,238,0.18)"/>'
        '<ellipse cx="970" cy="104" rx="125" ry="7" fill="rgba(14,116,144,0.22)"/>'
        '<ellipse cx="1310" cy="102" rx="95" ry="6" fill="rgba(56,189,248,0.16)"/>'
        '<g fill="#120E0B">'
        '<circle cx="145" cy="96" r="3"/><circle cx="388" cy="108" r="2.5"/>'
        '<circle cx="515" cy="99" r="3.5"/><circle cx="745" cy="112" r="2.8"/>'
        '<circle cx="882" cy="98" r="2.4"/><circle cx="1105" cy="110" r="3.2"/>'
        '<circle cx="1220" cy="97" r="2.6"/><circle cx="1390" cy="111" r="3"/>'
        "</g>"
        + splash_svg
        + "</svg>"
        "</div>"
    )

    return (
        '<div class="mz-atmosphere" aria-hidden="true">'
        '<div class="mz-aurora-orb orb-1"></div>'
        '<div class="mz-aurora-orb orb-2"></div>'
        + "".join(rain_parts)
        + ground_html
        + "</div>"
    )


def hero_ground_contour():
    return (
        '<div class="hero-ground" aria-hidden="true">'
        '<svg viewBox="0 0 1200 72" preserveAspectRatio="none" class="hero-ground-svg">'
        '<path d="M0,42 C210,16 420,60 660,34 C880,10 1060,52 1200,32 L1200,72 L0,72 Z" fill="rgba(26,21,18,0.52)"/>'
        '<path d="M0,52 C190,34 400,68 620,48 C840,28 1030,64 1200,46 L1200,72 L0,72 Z" fill="rgba(18,14,11,0.72)"/>'
        '<path d="M0,52 C190,34 400,68 620,48 C840,28 1030,64 1200,46" fill="none" stroke="rgba(103,232,249,0.28)" stroke-width="2"/>'
        "</svg>"
        "</div>"
    )


def hydro_radar_inner():
    return (
        '<div class="radar-inline">'
        '<div class="radar-ring r1"></div>'
        '<div class="radar-ring r2"></div>'
        '<div class="radar-ring r3"></div>'
        '<div class="radar-sweep"></div>'
        '<svg viewBox="0 0 220 175" class="radar-icon" xmlns="http://www.w3.org/2000/svg">'
        "<defs>"
        '<linearGradient id="cg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#F0F9FF"/>'
        '<stop offset="55%" stop-color="#67E8F9"/>'
        '<stop offset="100%" stop-color="#0284C7"/>'
        "</linearGradient>"
        '<linearGradient id="dg" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#CFFAFE"/>'
        '<stop offset="100%" stop-color="#06B6D4"/>'
        "</linearGradient>"
        "</defs>"
        '<circle cx="152" cy="46" r="24" fill="rgba(56,189,248,0.34)"/>'
        '<circle cx="152" cy="46" r="15" fill="#7DD3FC" opacity="0.92"/>'
        '<path d="M56 102h96c19 0 33-13 33-30 0-15-11-28-26-30-4-20-21-35-42-35-20 0-37 14-42 33-18 2-31 16-31 33 0 16 14 29 31 29z" fill="url(#cg)" opacity="0.96"/>'
        '<rect class="svg-drop d1" x="72" y="114" width="6" height="24" rx="3" fill="url(#dg)"/>'
        '<rect class="svg-drop d2" x="102" y="118" width="6" height="30" rx="3" fill="url(#dg)"/>'
        '<rect class="svg-drop d3" x="132" y="114" width="6" height="26" rx="3" fill="url(#dg)"/>'
        '<rect class="svg-drop d4" x="158" y="120" width="6" height="20" rx="3" fill="url(#dg)"/>'
        "</svg>"
        '<div class="radar-caption">SATELIT AKTIF • -7.46°, 112.52°</div>'
        "</div>"
    )


hero_b64 = img_to_base64("assets/cerah_berawan.png")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

@keyframes auroraShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes orbDrift {
    0%, 100% { transform: translate(0px, 0px) scale(1); }
    50% { transform: translate(40px, -28px) scale(1.12); }
}

@keyframes rainStreak {
    0% { transform: translate3d(0, -14vh, 0) rotate(11deg); opacity: 0; }
    12% { opacity: 1; }
    86% { opacity: 0.72; }
    100% { transform: translate3d(-10vw, 108vh, 0) rotate(11deg); opacity: 0; }
}

@keyframes splashPulse {
    0% { transform: scale(0.3); opacity: 0; }
    35% { opacity: 0.75; }
    100% { transform: scale(1.9); opacity: 0; }
}

@keyframes floatBob {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-9px); }
}

@keyframes radarSpin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

@keyframes radarPulse {
    0% { transform: scale(0.85); opacity: 0.85; }
    100% { transform: scale(2.1); opacity: 0; }
}

@keyframes svgDrop {
    0% { transform: translateY(-6px); opacity: 0; }
    25% { opacity: 1; }
    100% { transform: translateY(24px); opacity: 0; }
}

@keyframes riseIn {
    0% { opacity: 0; transform: translateY(14px); }
    100% { opacity: 1; transform: translateY(0px); }
}

html, body {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 16px !important;
    color: #E2F1FF !important;
}

.stApp {
    background:
        radial-gradient(circle at 12% 16%, rgba(34, 211, 238, 0.20), transparent 36%),
        radial-gradient(circle at 86% 12%, rgba(56, 189, 248, 0.24), transparent 38%),
        linear-gradient(180deg, #020A14 0%, #051A30 38%, #072A48 74%, #10161B 92%, #14100D 100%) !important;
    background-attachment: fixed !important;
    color: #E2F1FF !important;
    min-height: 100vh !important;
}

div[data-testid="stElementContainer"]:has(.mz-atmosphere),
div[data-testid="stMarkdown"]:has(.mz-atmosphere) {
    height: 0 !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: visible !important;
}

.mz-atmosphere {
    position: fixed;
    inset: 0;
    overflow: hidden;
    pointer-events: none;
    z-index: 0;
}

.mz-aurora-orb {
    position: absolute;
    border-radius: 50%;
    filter: blur(90px);
    opacity: 0.36;
    animation: orbDrift 18s ease-in-out infinite;
}

.orb-1 { width: 42vw; height: 42vw; top: -12vw; left: -6vw; background: rgba(6, 182, 212, 0.42); }
.orb-2 { width: 38vw; height: 38vw; top: 4vh; right: -8vw; background: rgba(56, 189, 248, 0.34); animation-delay: -6s; }

.mz-rain-far, .mz-rain-near {
    position: fixed;
    top: -120px;
    border-radius: 999px;
    pointer-events: none;
    animation: rainStreak linear infinite;
}

.mz-rain-far {
    width: 1.5px;
    background: linear-gradient(to bottom, transparent, rgba(165, 243, 252, 0.55));
}

.mz-rain-near {
    width: 2.2px;
    background: linear-gradient(to bottom, transparent, rgba(103, 232, 249, 0.90));
    box-shadow: 0 0 8px rgba(34, 211, 238, 0.45);
}

.mz-ground {
    position: fixed;
    left: 0;
    right: 0;
    bottom: 0;
    height: 118px;
    pointer-events: none;
    z-index: 1;
}

.mz-ground-svg {
    width: 100%;
    height: 100%;
    display: block;
}

.mz-splash {
    fill: none;
    stroke: rgba(125, 211, 252, 0.72);
    stroke-width: 1.4;
    transform-box: fill-box;
    transform-origin: center;
    animation: splashPulse 2.2s ease-out infinite;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    background-color: transparent !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
    box-shadow: none !important;
    border: none !important;
    height: auto !important;
}

div[data-testid="stDecoration"] {
    display: none !important;
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    position: relative !important;
    z-index: 2 !important;
}

.block-container {
    padding: 4rem 2.4rem 7.5rem 2.4rem !important;
    max-width: 97% !important;
    width: 100% !important;
    animation: riseIn 0.45s ease both;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: #E2F1FF !important;
    font-size: 16px !important;
    line-height: 1.65 !important;
}

[data-testid="stMarkdownContainer"] strong {
    color: #67E8F9 !important;
}

[data-testid="stMarkdownContainer"] code {
    background: rgba(34, 211, 238, 0.16) !important;
    color: #67E8F9 !important;
    border: 1px solid rgba(103, 232, 249, 0.35) !important;
    border-radius: 8px !important;
    padding: 2px 8px !important;
    font-size: 15px !important;
    font-weight: 700 !important;
}

.coord-chip {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 999px;
    background: rgba(34, 211, 238, 0.16);
    border: 1px solid rgba(103, 232, 249, 0.42);
    color: #7CEBFF !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    font-variant-numeric: tabular-nums;
    margin: 0 3px;
}

[data-testid="stCaptionContainer"] p,
.stCaption p {
    color: #93C5FD !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

/* Navbar Brand */
.brand-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
    height: 48px;
    min-height: 48px;
    margin: 0;
}

.brand-dot {
    width: 14px;
    height: 14px;
    border-radius: 50%;
    background: #22D3EE;
    box-shadow: 0 0 18px #22D3EE;
    position: relative;
    flex-shrink: 0;
}

.brand-dot::after {
    content: "";
    position: absolute;
    inset: -4px;
    border-radius: 50%;
    border: 2px solid #67E8F9;
    animation: radarPulse 2.1s infinite;
}

.brand-text {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 30px !important;
    font-weight: 700 !important;
    letter-spacing: 0.1em !important;
    line-height: 1 !important;
    background: linear-gradient(90deg, #FFFFFF 0%, #67E8F9 52%, #38BDF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

div[data-testid="stButton"],
div[data-testid="stDownloadButton"],
div[data-testid="stSelectbox"] {
    margin: 0 !important;
}

div.stButton > button,
div.stDownloadButton > button {
    border-radius: 14px !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    border: 1px solid rgba(103, 232, 249, 0.36) !important;
    background: rgba(7, 32, 58, 0.90) !important;
    color: #E0F2FE !important;
    backdrop-filter: none !important;
    transition: all 0.2s ease !important;
    padding: 0 16px !important;
    height: 48px !important;
    min-height: 48px !important;
    max-height: 48px !important;
    box-sizing: border-box !important;
    white-space: nowrap !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    margin: 0 !important;
    box-shadow: 0 4px 12px rgba(2, 12, 27, 0.35) !important;
}

div.stButton > button p,
div.stDownloadButton > button p,
div.stButton > button span,
div.stDownloadButton > button span {
    color: inherit !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    line-height: 1.2 !important;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    border-color: #22D3EE !important;
    color: #FFFFFF !important;
    background: rgba(14, 116, 144, 0.72) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 12px 28px rgba(34, 211, 238, 0.28) !important;
}

div.stButton > button[kind="primary"],
div.stDownloadButton > button[kind="primary"],
div.stButton > button[data-testid*="primary"],
div.stDownloadButton > button[data-testid*="primary"] {
    background: linear-gradient(120deg, #0284C7 0%, #06B6D4 52%, #22D3EE 100%) !important;
    color: #021322 !important;
    font-weight: 800 !important;
    border: 1px solid rgba(165, 243, 252, 0.65) !important;
    box-shadow: 0 4px 14px rgba(34, 211, 238, 0.28) !important;
}

div.stButton > button[kind="primary"]:hover,
div.stDownloadButton > button[kind="primary"]:hover {
    background: linear-gradient(120deg, #0EA5E9 0%, #22D3EE 55%, #67E8F9 100%) !important;
    color: #021322 !important;
}

label,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span,
.stSelectbox label p,
.stNumberInput label p {
    color: #BAE6FD !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    margin-bottom: 4px !important;
}

div[data-testid="stNumberInputContainer"],
div[data-testid="stNumberInput"] div[data-baseweb="input"],
div[data-testid="stNumberInput"] div[data-baseweb="base-input"],
div[data-testid="stNumberInput"] div[data-baseweb="input"] > div {
    background-color: #041A30 !important;
    background: #041A30 !important;
    border-color: rgba(56, 189, 248, 0.45) !important;
    border-radius: 12px !important;
    color: #FFFFFF !important;
}

div[data-testid="stNumberInputContainer"] {
    border: 1px solid rgba(56, 189, 248, 0.45) !important;
    overflow: hidden !important;
}

div[data-testid="stNumberInput"] input,
div[data-testid="stNumberInputField"] {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    background: transparent !important;
    background-color: transparent !important;
    font-size: 17px !important;
    font-weight: 700 !important;
    font-variant-numeric: tabular-nums !important;
    padding: 10px 14px !important;
}

div[data-testid="stNumberInput"] button,
button[data-testid="stNumberInputStepDown"],
button[data-testid="stNumberInputStepUp"] {
    background: rgba(14, 116, 144, 0.40) !important;
    color: #E0F2FE !important;
    border: none !important;
    border-left: 1px solid rgba(56, 189, 248, 0.28) !important;
}

div[data-testid="stNumberInput"] button:hover {
    background: rgba(34, 211, 238, 0.45) !important;
    color: #FFFFFF !important;
}

div[data-testid="stNumberInput"] button svg {
    fill: #FFFFFF !important;
    stroke: #FFFFFF !important;
}

div[data-testid="stSelectbox"] > div:last-of-type {
    background: #041A30 !important;
    background-color: #041A30 !important;
    border: 1px solid rgba(103, 232, 249, 0.36) !important;
    border-radius: 14px !important;
    height: 48px !important;
    min-height: 48px !important;
    max-height: 48px !important;
    box-sizing: border-box !important;
    padding: 0 10px !important;
    display: flex !important;
    align-items: center !important;
    overflow: hidden !important;
    box-shadow: 0 4px 12px rgba(2, 12, 27, 0.35) !important;
    margin: 0 !important;
}

div[data-testid="stSelectbox"] > div:last-of-type:focus-within {
    border-color: #22D3EE !important;
    box-shadow: 0 0 0 2px rgba(34, 211, 238, 0.25) !important;
}

div[data-testid="stSelectbox"] > div:last-of-type > div {
    width: 100% !important;
}

div[data-testid="stSelectbox"] > div:last-of-type * {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-size: 15px !important;
    font-weight: 700 !important;
}

div[data-testid="stSelectbox"] > div:last-of-type svg {
    fill: #67E8F9 !important;
    color: #67E8F9 !important;
}

div[data-baseweb="popover"] > div,
ul[data-baseweb="menu"],
ul[role="listbox"],
div[data-testid="stSelectboxVirtualDropdown"] {
    background: #061E38 !important;
    background-color: #061E38 !important;
    border: 1px solid rgba(56, 189, 248, 0.48) !important;
    border-radius: 14px !important;
}

li[role="option"],
div[role="option"] {
    background: transparent !important;
    color: #E0F2FE !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    padding: 10px 16px !important;
}

li[role="option"]:hover,
li[role="option"][aria-selected="true"],
div[role="option"]:hover,
div[role="option"][aria-selected="true"] {
    background: rgba(34, 211, 238, 0.25) !important;
    color: #FFFFFF !important;
}

.hero-stage {
    position: relative;
    overflow: hidden;
    border-radius: 30px;
    padding: 48px 56px 68px 56px;
    background:
        radial-gradient(circle at 80% 40%, rgba(34, 211, 238, 0.26), transparent 44%),
        radial-gradient(circle at 12% 85%, rgba(14, 116, 144, 0.28), transparent 46%),
        linear-gradient(128deg, rgba(4, 24, 46, 0.92) 0%, rgba(8, 52, 86, 0.86) 56%, rgba(6, 78, 112, 0.84) 100%);
    border: 1px solid rgba(103, 232, 249, 0.36);
    box-shadow: 0 28px 65px rgba(2, 12, 27, 0.62), inset 0 1px 0 rgba(255, 255, 255, 0.14);
    backdrop-filter: blur(20px);
    margin-bottom: 18px;
}

.hero-grid {
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: minmax(0, 1.55fr) minmax(260px, 0.85fr);
    align-items: center;
    gap: 36px;
}

@media (max-width: 960px) {
    .hero-grid {
        grid-template-columns: 1fr;
        gap: 24px;
    }
    .hero-stage {
        padding: 32px 26px 56px 26px;
    }
}

.hero-ground {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 70px;
    pointer-events: none;
    z-index: 1;
}

.hero-ground-svg {
    width: 100%;
    height: 100%;
    display: block;
}

.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 18px;
    border-radius: 999px;
    font-size: 13px !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    background: rgba(34, 211, 238, 0.16);
    border: 1px solid rgba(103, 232, 249, 0.44);
    color: #A5F3FC !important;
    margin-bottom: 18px;
}

[data-testid="stMarkdownContainer"] h1.hero-title,
h1.hero-title {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: clamp(48px, 5vw, 76px) !important;
    font-weight: 700 !important;
    letter-spacing: 0.03em !important;
    line-height: 1.02 !important;
    margin: 0 0 12px 0 !important;
    padding: 0 !important;
    background: linear-gradient(95deg, #FFFFFF 0%, #CFFAFE 52%, #38BDF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: clamp(20px, 2vw, 28px) !important;
    color: #7DD3FC !important;
    font-weight: 600 !important;
    margin: 0 0 14px 0 !important;
    line-height: 1.3 !important;
}

[data-testid="stMarkdownContainer"] p.hero-desc,
p.hero-desc {
    color: #E0F2FE !important;
    font-size: 17px !important;
    line-height: 1.72 !important;
    max-width: 780px;
    margin: 0 0 20px 0 !important;
}

.hero-meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
}

.hero-meta-pill {
    padding: 7px 15px;
    border-radius: 999px;
    background: rgba(4, 22, 42, 0.56);
    border: 1px solid rgba(103, 232, 249, 0.30);
    color: #E0F2FE !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}

.hero-visual {
    display: flex;
    align-items: center;
    justify-content: center;
    animation: floatBob 5.4s ease-in-out infinite;
}

.hero-visual img {
    width: 100%;
    max-width: 390px;
    max-height: 320px;
    object-fit: cover;
    border-radius: 24px;
    border: 1px solid rgba(103, 232, 249, 0.36);
    box-shadow: 0 20px 44px rgba(2, 12, 27, 0.55);
}

.radar-inline {
    position: relative;
    width: 290px;
    height: 290px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}

.radar-ring {
    position: absolute;
    border-radius: 50%;
    border: 1.5px dashed rgba(103, 232, 249, 0.34);
    pointer-events: none;
}

.r1 { width: 135px; height: 135px; }
.r2 { width: 215px; height: 215px; }
.r3 { width: 285px; height: 285px; }

.radar-sweep {
    position: absolute;
    width: 285px;
    height: 285px;
    border-radius: 50%;
    background: conic-gradient(from 0deg, rgba(34, 211, 238, 0.36), transparent 72deg);
    animation: radarSpin 6.5s linear infinite;
    pointer-events: none;
}

.radar-icon {
    width: 205px;
    position: relative;
    z-index: 2;
    filter: drop-shadow(0 12px 24px rgba(34, 211, 238, 0.38));
}

.svg-drop { animation: svgDrop 1.45s linear infinite; }
.d1 { animation-delay: 0s; }
.d2 { animation-delay: -0.45s; }
.d3 { animation-delay: -0.9s; }
.d4 { animation-delay: -0.25s; }

.radar-caption {
    position: relative;
    z-index: 2;
    margin-top: 6px;
    padding: 6px 14px;
    border-radius: 999px;
    background: rgba(4, 22, 42, 0.78);
    border: 1px solid rgba(103, 232, 249, 0.42);
    color: #A5F3FC !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em;
    white-space: nowrap;
}

.kpi-card {
    background: rgba(6, 26, 48, 0.80);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(103, 232, 249, 0.30);
    border-radius: 22px;
    padding: 24px 26px;
    box-shadow: 0 14px 34px rgba(2, 12, 27, 0.44);
    transition: all 0.24s ease;
    height: 100%;
    position: relative;
    overflow: hidden;
}

.kpi-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 4px;
    background: linear-gradient(90deg, #22D3EE, #38BDF8, #0284C7, #6366F1);
}

.kpi-card:hover {
    transform: translateY(-5px);
    border-color: rgba(34, 211, 238, 0.65);
    box-shadow: 0 22px 44px rgba(6, 182, 212, 0.28);
}

.kpi-label {
    font-size: 13px !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #67E8F9 !important;
    margin-bottom: 8px;
}

.kpi-val {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 32px !important;
    font-weight: 700 !important;
    color: #FFFFFF !important;
    line-height: 1.15 !important;
    font-variant-numeric: tabular-nums;
}

.kpi-sub {
    font-size: 15px !important;
    color: #BAE6FD !important;
    margin-top: 8px;
    font-weight: 500 !important;
}

.page-title {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: clamp(28px, 2.8vw, 38px) !important;
    font-weight: 700 !important;
    color: #FFFFFF !important;
    margin: 6px 0 8px 0 !important;
    display: flex;
    align-items: center;
    gap: 14px;
    line-height: 1.2 !important;
}

.page-title::before {
    content: "";
    width: 9px;
    height: 36px;
    border-radius: 999px;
    background: linear-gradient(180deg, #67E8F9, #0284C7);
    box-shadow: 0 0 16px rgba(34, 211, 238, 0.6);
    flex-shrink: 0;
}

.sec-hdr {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 24px !important;
    font-weight: 700 !important;
    color: #F0F9FF !important;
    margin: 30px 0 14px 0 !important;
    display: flex;
    align-items: center;
    gap: 12px;
    line-height: 1.25 !important;
}

.sec-hdr::before {
    content: "";
    width: 8px;
    height: 26px;
    border-radius: 999px;
    background: linear-gradient(180deg, #22D3EE, #0284C7);
    box-shadow: 0 0 12px rgba(34, 211, 238, 0.55);
    flex-shrink: 0;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(6, 26, 48, 0.78) !important;
    backdrop-filter: blur(18px) !important;
    border: 1px solid rgba(103, 232, 249, 0.28) !important;
    border-radius: 22px !important;
    padding: 24px 26px !important;
    box-shadow: 0 16px 38px rgba(2, 12, 27, 0.45) !important;
    box-sizing: border-box !important;
}

.result-card {
    background: rgba(6, 26, 48, 0.78);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(103, 232, 249, 0.30);
    border-radius: 22px;
    padding: 28px;
    box-shadow: 0 16px 38px rgba(2, 12, 27, 0.45);
    box-sizing: border-box;
    width: 100%;
}

.result-pill {
    display: inline-block;
    padding: 7px 18px;
    border-radius: 999px;
    background: rgba(34, 211, 238, 0.18);
    border: 1px solid rgba(103, 232, 249, 0.48);
    color: #A5F3FC !important;
    font-size: 14px !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.result-title {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 44px !important;
    font-weight: 700 !important;
    color: #FFFFFF !important;
    margin: 12px 0 6px 0 !important;
    line-height: 1.12 !important;
}

.result-conf {
    font-size: 16px !important;
    color: #67E8F9 !important;
    font-weight: 600 !important;
    margin-bottom: 16px;
}

.result-desc-box {
    background: rgba(8, 47, 73, 0.80);
    border: 1px solid rgba(56, 189, 248, 0.42);
    border-left: 5px solid #22D3EE;
    border-radius: 14px;
    padding: 18px 20px;
    color: #E0F2FE !important;
    font-size: 16px !important;
    line-height: 1.65 !important;
    font-weight: 500 !important;
    margin-top: 12px;
    box-sizing: border-box;
}

.mz-table-wrap {
    width: 100%;
    overflow-x: auto;
    border-radius: 20px;
    border: 1px solid rgba(103, 232, 249, 0.30);
    background: rgba(5, 22, 41, 0.88);
    backdrop-filter: blur(18px);
    box-shadow: 0 16px 40px rgba(2, 12, 27, 0.50);
    margin-bottom: 12px;
}

.mz-table-wrap table.mz-table,
[data-testid="stMarkdownContainer"] table.mz-table {
    width: 100% !important;
    table-layout: fixed !important;
    border-collapse: collapse !important;
    border-spacing: 0 !important;
    border: none !important;
    margin: 0 !important;
    background: transparent !important;
}

.mz-table-wrap table.mz-table thead tr,
[data-testid="stMarkdownContainer"] table.mz-table thead tr {
    border: none !important;
    background: linear-gradient(180deg, rgba(14, 116, 144, 0.58), rgba(7, 45, 76, 0.82)) !important;
}

.mz-table-wrap table.mz-table thead th,
[data-testid="stMarkdownContainer"] table.mz-table thead th {
    border: none !important;
    border-bottom: 2px solid rgba(34, 211, 238, 0.48) !important;
    color: #A5F3FC !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 14px !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
    padding: 16px 20px !important;
    background: transparent !important;
    vertical-align: middle !important;
    line-height: 1.3 !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}

.mz-table-wrap table.mz-table tbody tr,
[data-testid="stMarkdownContainer"] table.mz-table tbody tr {
    border: none !important;
    background: transparent !important;
}

.mz-table-wrap table.mz-table tbody td,
[data-testid="stMarkdownContainer"] table.mz-table tbody td {
    border: none !important;
    border-bottom: 1px solid rgba(125, 211, 252, 0.14) !important;
    color: #F0F9FF !important;
    padding: 16px 20px !important;
    vertical-align: middle !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    line-height: 1.45 !important;
    word-wrap: break-word !important;
    overflow-wrap: break-word !important;
}

.mz-table-wrap table.mz-table tbody tr:last-child td,
[data-testid="stMarkdownContainer"] table.mz-table tbody tr:last-child td {
    border-bottom: none !important;
}

.mz-table-wrap table.mz-table tbody tr:nth-child(even) td,
[data-testid="stMarkdownContainer"] table.mz-table tbody tr:nth-child(even) td {
    background: rgba(12, 43, 74, 0.28);
}

.mz-table-wrap table.mz-table tbody tr:hover td,
[data-testid="stMarkdownContainer"] table.mz-table tbody tr:hover td {
    background: rgba(34, 211, 238, 0.14) !important;
}

.mz-table-wrap table.mz-table tbody tr.row-best td:first-child,
[data-testid="stMarkdownContainer"] table.mz-table tbody tr.row-best td:first-child {
    box-shadow: inset 5px 0 0 #22D3EE;
}

.ta-left { text-align: left !important; }
.ta-right { text-align: right !important; font-variant-numeric: tabular-nums !important; white-space: nowrap !important; }
.ta-center { text-align: center !important; white-space: nowrap !important; }

.mz-bar-cell {
    display: flex;
    align-items: center;
    gap: 18px;
    width: 100%;
}

.mz-bar-track {
    flex: 1;
    height: 13px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.20);
    overflow: hidden;
    min-width: 80px;
}

.mz-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #0284C7 0%, #22D3EE 60%, #67E8F9 100%);
    box-shadow: 0 0 12px rgba(34, 211, 238, 0.55);
}

.mz-bar-val {
    min-width: 88px;
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-size: 16px !important;
    font-weight: 700 !important;
    color: #FFFFFF !important;
    flex-shrink: 0;
}

.mz-badge {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 999px;
    font-size: 14px !important;
    font-weight: 700 !important;
    border: 1px solid transparent;
    white-space: nowrap;
}

.badge-ok { background: rgba(6, 78, 59, 0.85); color: #A7F3D0 !important; border-color: rgba(52, 211, 153, 0.48); }
.badge-warn { background: rgba(120, 53, 15, 0.88); color: #FDE68A !important; border-color: rgba(251, 191, 36, 0.48); }
.badge-high { background: rgba(127, 29, 29, 0.88); color: #FECACA !important; border-color: rgba(248, 113, 113, 0.48); }
.badge-neutral { background: rgba(30, 41, 59, 0.90); color: #CBD5E1 !important; border-color: rgba(148, 163, 184, 0.40); }

div[data-testid="stDataFrame"] {
    border-radius: 18px !important;
    overflow: hidden !important;
    border: 1px solid rgba(56, 189, 248, 0.36) !important;
    box-shadow: 0 16px 38px rgba(2, 12, 27, 0.48) !important;
    background: rgba(5, 22, 41, 0.94) !important;
}

div[data-testid="stAlert"] {
    background: rgba(8, 47, 73, 0.82) !important;
    border: 1px solid rgba(56, 189, 248, 0.42) !important;
    border-left: 5px solid #22D3EE !important;
    border-radius: 14px !important;
    color: #E0F2FE !important;
}

div[data-testid="stAlert"] p {
    color: #E0F2FE !important;
    font-size: 16px !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px !important;
    background: rgba(6, 26, 48, 0.86) !important;
    padding: 8px !important;
    border-radius: 16px !important;
    border: 1px solid rgba(103, 232, 249, 0.30) !important;
    margin-bottom: 16px !important;
}

.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
    background: transparent !important;
    height: 0 !important;
    border: none !important;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 12px !important;
    padding: 12px 24px !important;
    height: auto !important;
    border: 1px solid transparent !important;
    background: transparent !important;
    color: #BAE6FD !important;
    font-weight: 600 !important;
    font-size: 16px !important;
    margin: 0 !important;
}

.stTabs [data-baseweb="tab"] p,
.stTabs [data-baseweb="tab"] span,
.stTabs [data-baseweb="tab"] div {
    color: inherit !important;
    font-weight: inherit !important;
    font-size: 16px !important;
    white-space: nowrap !important;
}

.stTabs [data-baseweb="tab"]:hover {
    background: rgba(34, 211, 238, 0.16) !important;
    color: #FFFFFF !important;
}

.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(120deg, #0284C7 0%, #06B6D4 55%, #22D3EE 100%) !important;
    color: #021322 !important;
    font-weight: 800 !important;
    box-shadow: 0 8px 22px rgba(34, 211, 238, 0.35) !important;
}

.param-box {
    background: rgba(6, 26, 48, 0.84);
    border: 1px solid rgba(56, 189, 248, 0.30);
    border-left: 5px solid #22D3EE;
    border-radius: 16px;
    padding: 22px 26px;
    margin-bottom: 14px;
    backdrop-filter: blur(16px);
    transition: all 0.22s ease;
}

.param-box:hover {
    transform: translateX(6px);
    border-color: rgba(34, 211, 238, 0.65);
}

.param-name {
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    color: #67E8F9 !important;
    font-size: 20px !important;
    line-height: 1.3 !important;
}

.param-desc {
    color: #E0F2FE !important;
    font-size: 16px !important;
    margin-top: 6px;
    line-height: 1.65 !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown(weather_atmosphere(), unsafe_allow_html=True)


@st.cache_resource
def muat_sistem():
    csv_path = "dataset_tarik_nasapower_t1_2020_2025.csv"
    if not os.path.exists(csv_path):
        csv_path = os.path.join("data", csv_path)
    return jalankan_semua_model(csv_path)


def _heat_style(val, vmin, vmax):
    if pd.isna(val) or not isinstance(val, (int, float, np.number)):
        return ""
    ratio = 0.5 if vmax <= vmin else float(np.clip((val - vmin) / (vmax - vmin), 0.0, 1.0))
    alpha = 0.16 + ratio * 0.42
    r = int(8 + ratio * 26)
    g = int(76 + ratio * 135)
    b = int(116 + ratio * 122)
    return f"background:rgba({r},{g},{b},{alpha:.2f});color:#FFFFFF;"


def _badge_html(val):
    s = html.escape(str(val))
    low = str(val).strip().lower()
    if low in ("signifikan", "rendah"):
        cls = "badge-ok"
    elif low == "sedang":
        cls = "badge-warn"
    elif low == "tinggi":
        cls = "badge-high"
    else:
        cls = "badge-neutral"
    return f'<span class="mz-badge {cls}">{s}</span>'


def _auto_widths(df, cols, badge_cols, bar_cols):
    weights = []
    for c in cols:
        if c in bar_cols:
            weights.append(3.6)
        elif c in badge_cols:
            weights.append(1.5)
        elif pd.api.types.is_numeric_dtype(df[c]):
            weights.append(1.2)
        else:
            weights.append(2.4)
    total = sum(weights) or 1.0
    return [f"{(w / total) * 100:.2f}%" for w in weights]


def render_table(
    df,
    fmt_map=None,
    heat_cols=None,
    bar_cols=None,
    badge_cols=None,
    col_widths=None,
    highlight_first=False,
):
    fmt_map = fmt_map or {}
    heat_cols = set(heat_cols or [])
    bar_cols = bar_cols or {}
    badge_cols = set(badge_cols or [])

    cols = list(df.columns)
    if not cols:
        return

    widths = col_widths if (col_widths and len(col_widths) == len(cols)) else _auto_widths(df, cols, badge_cols, bar_cols)
    colgroup = "<colgroup>" + "".join(f'<col style="width:{w};">' for w in widths) + "</colgroup>"

    align_map = {}
    ranges = {}
    for c in cols:
        if c in badge_cols:
            align_map[c] = "ta-center"
        elif c in bar_cols:
            align_map[c] = "ta-left"
        elif pd.api.types.is_numeric_dtype(df[c]):
            align_map[c] = "ta-right"
        else:
            align_map[c] = "ta-left"

        if c in heat_cols and pd.api.types.is_numeric_dtype(df[c]):
            ser = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(ser) > 0:
                ranges[c] = (float(ser.min()), float(ser.max()))

    thead = "".join(
        f'<th class="{align_map[c]}">{html.escape(str(c).replace("_", " "))}</th>'
        for c in cols
    )

    body_rows = []
    for idx, (_, row) in enumerate(df.iterrows()):
        row_cls = ' class="row-best"' if (highlight_first and idx == 0) else ""
        tds = []
        for c in cols:
            val = row[c]
            cls = align_map[c]
            style = ""

            if c in badge_cols:
                cell_html = _badge_html(val)
            elif c in bar_cols:
                num = float(val) if pd.notna(val) else 0.0
                vmax = bar_cols[c]
                pct = float(np.clip((num / vmax) * 100.0, 0.0, 100.0)) if vmax > 0 else 0.0
                fmt = fmt_map.get(c, "{:.4f}")
                text = fmt.format(num) if pd.notna(val) else "-"
                cell_html = (
                    f'<div class="mz-bar-cell">'
                    f'<div class="mz-bar-track"><div class="mz-bar-fill" style="width:{pct:.1f}%;"></div></div>'
                    f'<span class="mz-bar-val">{html.escape(text)}</span>'
                    f"</div>"
                )
            else:
                if pd.isna(val):
                    text = "-"
                elif c in fmt_map:
                    text = fmt_map[c].format(val)
                elif isinstance(val, (float, np.floating)):
                    text = f"{val:.4f}"
                elif isinstance(val, (int, np.integer)):
                    text = f"{val:,}"
                else:
                    text = str(val)
                cell_html = html.escape(text)
                if c in ranges:
                    style = f' style="{_heat_style(val, ranges[c][0], ranges[c][1])}"'

            tds.append(f'<td class="{cls}"{style}>{cell_html}</td>')
        body_rows.append(f"<tr{row_cls}>{''.join(tds)}</tr>")

    table_html = (
        '<div class="mz-table-wrap">'
        '<table class="mz-table">'
        f"{colgroup}"
        f"<thead><tr>{thead}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
        "</div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def kpi_card(label, value, sub=""):
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{value}</div>'
        f"{sub_html}</div>",
        unsafe_allow_html=True,
    )


sistem = muat_sistem()
pre = sistem["pre"]
df_all = pre.df
tabel_ringkas = sistem["tabel_ringkas"]

ASSET_MAP = {
    "Tidak Hujan": "assets/tidak_hujan.png",
    "Hujan Ringan": "assets/hujan_ringan.png",
    "Hujan Sedang": "assets/hujan_sedang.png",
    "Hujan Lebat": "assets/hujan_lebat.png",
}

DESKRIPSI_KATEGORI = {
    "Tidak Hujan": "Kelas curah hujan t+1 berada pada rentang < 0,5 mm. Kondisi cenderung cerah hingga berawan.",
    "Hujan Ringan": "Kelas curah hujan t+1 berada pada rentang 0,5 hingga < 20 mm. Disarankan membawa payung atau jas hujan ringan.",
    "Hujan Sedang": "Kelas curah hujan t+1 berada pada rentang 20 hingga 50 mm. Waspadai genangan lokal dan jarak pandang berkurang.",
    "Hujan Lebat": "Kelas curah hujan t+1 berada pada rentang > 50 mm. Siaga potensi angin kencang, petir, dan genangan tinggi.",
}

if "halaman" not in st.session_state:
    st.session_state["halaman"] = "Dashboard"

nav_cols = st.columns([1.85, 1.05, 1.35, 1.6, 1.35, 1.0], gap="small", vertical_alignment="center")
with nav_cols[0]:
    st.markdown(
        '<div class="brand-wrap"><span class="brand-dot"></span><span class="brand-text">MIZURORA</span></div>',
        unsafe_allow_html=True,
    )
nav_items = [
    ("Dashboard", 1),
    ("Klasifikasi Hujan", 2),
    ("Evaluasi Model", 3),
    ("Data Meteorologi", 4),
    ("Info Kelas", 5),
]
for label_nav, idx in nav_items:
    with nav_cols[idx]:
        if st.button(
            label_nav,
            use_container_width=True,
            type="primary" if st.session_state["halaman"] == label_nav else "secondary",
            key=f"nav_{idx}",
        ):
            st.session_state["halaman"] = label_nav
            st.rerun()

st.write("")
halaman = st.session_state["halaman"]

if halaman == "Dashboard":
    if hero_b64:
        right_visual = f'<img src="data:image/png;base64,{hero_b64}" alt="Cuaca Tarik Sidoarjo" />'
    else:
        right_visual = hydro_radar_inner()

    st.markdown(
        f'<div class="hero-stage">'
        f'<div class="hero-grid">'
        f'<div class="hero-copy">'
        f'<div class="hero-tag">🛰️ NASA POWER Satellite • Kec. Tarik, Sidoarjo</div>'
        f'<h1 class="hero-title">MIZURORA</h1>'
        f'<div class="hero-sub">Sistem Klasifikasi Kategori Curah Hujan (t+1)</div>'
        f'<p class="hero-desc">'
        f"Platform klasifikasi multikelas curah hujan harian berikutnya (t+1) berbasis data satelit "
        f"NASA POWER periode 2020–2025 dengan 4 algoritma Machine Learning dan <strong>LDA</strong> sebagai model terbaik."
        f"</p>"
        f'<div class="hero-meta-row">'
        f'<span class="hero-meta-pill">Lintang -7.46 • Bujur 112.52</span>'
        f'<span class="hero-meta-pill">4 Kelas Hujan</span>'
        f'<span class="hero-meta-pill">Model Terbaik: Linear Discriminant Analysis (LDA)</span>'
        f"</div>"
        f"</div>"
        f'<div class="hero-visual">{right_visual}</div>'
        f"</div>"
        f"{hero_ground_contour()}"
        f"</div>",
        unsafe_allow_html=True,
    )

    b1, b2, _ = st.columns([1.2, 1.2, 2.6])
    with b1:
        if st.button("Mulai Klasifikasi", use_container_width=True, type="primary"):
            st.session_state["halaman"] = "Klasifikasi Hujan"
            st.rerun()
    with b2:
        if st.button("Lihat Evaluasi Model", use_container_width=True):
            st.session_state["halaman"] = "Evaluasi Model"
            st.rerun()

    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Lokasi Pengamatan", "Kec. Tarik", "Lat -7.46 • Lon 112.52")
    with c2:
        kpi_card("Periode Dataset", "2020 – 2025", "NASA POWER Daily (AG)")
    with c3:
        kpi_card("Jumlah Observasi", f"{len(df_all):,} Hari", f"Latih {len(sistem['X_train'])} • Uji {len(sistem['X_test'])}")
    with c4:
        kpi_card("Model Terbaik", "LDA", "Linear Discriminant Analysis")

    st.markdown('<div class="sec-hdr">Ringkasan Fitur Meteorologi Terkini (Hari t)</div>', unsafe_allow_html=True)
    latest = df_all.iloc[-1]
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        kpi_card("Suhu Rata-rata (T2M)", f"{latest['T2M']:.2f} °C", f"Maks {latest['T2M_MAX']:.1f}° • Min {latest['T2M_MIN']:.1f}°")
    with p2:
        kpi_card("Kelembapan Relatif", f"{latest['RH2M']:.2f} %", "RH2M Harian")
    with p3:
        kpi_card("Kecepatan Angin", f"{latest['WS2M']:.2f} m/s", f"Arah {latest['WD2M']:.1f}°")
    with p4:
        kpi_card("Tekanan & Radiasi", f"{latest['PS']:.2f} kPa", f"Radiasi {latest['ALLSKY_SFC_SW_DWN']:.2f}")

    st.markdown('<div class="sec-hdr">Distribusi 4 Kelas Hujan Hari Berikutnya (t+1)</div>', unsafe_allow_html=True)
    dist_df = Tampilan.distribusi({
        "Seluruh Data": df_all["target_hujan_t1"],
        "Data Latih": sistem["y_train"],
        "Data Uji": sistem["y_test"],
    })
    num_cols = [c for c in dist_df.columns if c != "Kategori Hujan"]
    pct_cols = [c for c in num_cols if str(c).startswith("%")]
    int_cols = [c for c in num_cols if not str(c).startswith("%")]
    fmt = {c: "{:.1f}%" for c in pct_cols}
    for c in int_cols:
        fmt[c] = "{:,.0f}"
    render_table(dist_df, fmt_map=fmt, heat_cols=int_cols)

    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(12, 4.2))
        fig.patch.set_facecolor("none")
        ax.set_facecolor("none")
        vc = df_all["target_hujan_t1"].value_counts().reindex(Tampilan.URUTAN, fill_value=0)
        colors = ["#67E8F9", "#22D3EE", "#0284C7", "#3B82F6"]
        bars = ax.bar(vc.index, vc.values, color=colors, edgecolor="none", width=0.52)
        ax.bar_label(bars, fmt="%d", fontsize=12, fontweight="bold", color="#FFFFFF", padding=5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#38BDF8")
        ax.spines["bottom"].set_color("#38BDF8")
        ax.tick_params(colors="#FFFFFF", labelsize=12)
        ax.grid(axis="y", linestyle="--", alpha=0.22, color="#7DD3FC")
        ax.set_ylabel("Jumlah Hari", fontweight="bold", color="#BAE6FD", fontsize=12)
        ax.set_title("Distribusi Kelas Target Curah Hujan (2020–2025)", fontweight="bold", color="#FFFFFF", fontsize=15, pad=14)
        plt.xticks(rotation=0, color="#FFFFFF", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)

elif halaman == "Klasifikasi Hujan":
    st.markdown('<div class="page-title">Klasifikasi Kategori Curah Hujan (t+1)</div>', unsafe_allow_html=True)
    st.write("Masukkan nilai fitur meteorologi hari ini (t) untuk mengklasifikasikan kategori curah hujan besok (t+1).")

    col_in, col_out = st.columns([1.08, 1.0], gap="large")
    latest = df_all.iloc[-1]
    model_keys = list(sistem["models"].keys())
    default_idx = model_keys.index("LDA") if "LDA" in model_keys else 0

    with col_in:
        with st.container(border=True):
            nama_model = st.selectbox(
                "Pilih Model Klasifikasi (Rekomendasi: LDA)",
                model_keys,
                index=default_idx,
            )
            st.write("")
            c_a, c_b = st.columns(2, gap="medium")
            with c_a:
                t2m = st.number_input("T2M — Suhu Rata-rata (°C)", value=float(latest["T2M"]), step=0.1)
                t2m_max = st.number_input("T2M_MAX — Suhu Maks (°C)", value=float(latest["T2M_MAX"]), step=0.1)
                t2m_min = st.number_input("T2M_MIN — Suhu Min (°C)", value=float(latest["T2M_MIN"]), step=0.1)
                rh2m = st.number_input("RH2M — Kelembapan (%)", value=float(latest["RH2M"]), min_value=0.0, max_value=100.0, step=0.5)
            with c_b:
                ws2m = st.number_input("WS2M — Kecepatan Angin (m/s)", value=float(latest["WS2M"]), min_value=0.0, step=0.1)
                wd2m = st.number_input("WD2M — Arah Angin (°)", value=float(latest["WD2M"]), min_value=0.0, max_value=360.0, step=1.0)
                sw = st.number_input("ALLSKY_SFC_SW_DWN — Radiasi", value=float(latest["ALLSKY_SFC_SW_DWN"]), min_value=0.0, step=0.1)
                ps = st.number_input("PS — Tekanan Permukaan (kPa)", value=float(latest["PS"]), min_value=80.0, max_value=110.0, step=0.05)
            st.write("")
            st.button("Klasifikasikan Sekarang", type="primary", use_container_width=True)

    input_dict = {
        "T2M": t2m, "T2M_MAX": t2m_max, "T2M_MIN": t2m_min, "RH2M": rh2m,
        "WS2M": ws2m, "WD2M": wd2m, "ALLSKY_SFC_SW_DWN": sw, "PS": ps,
    }
    X_in = pre.transform_input(input_dict)
    model_obj = sistem["models"][nama_model]
    pred = model_obj.estimator.predict(X_in)[0]
    probs = model_obj.estimator.predict_proba(X_in)[0]
    kelas = list(model_obj.estimator.classes_)
    conf = float(np.max(probs) * 100.0)

    with col_out:
        img_path = ASSET_MAP.get(pred)
        pred_b64 = img_to_base64(img_path) if img_path else ""
        img_html = (
            f'<div style="text-align:center;margin-bottom:16px;">'
            f'<img src="data:image/png;base64,{pred_b64}" '
            f'style="width:100%;max-height:270px;object-fit:cover;border-radius:18px;'
            f'border:1px solid rgba(103,232,249,0.36);box-shadow:0 16px 36px rgba(2,12,27,0.55);" />'
            f"</div>"
            if pred_b64
            else ""
        )
        pill_label = f"{nama_model} • Model Terbaik" if nama_model == "LDA" else nama_model

        st.markdown(
            f'<div class="result-card">'
            f'<span class="result-pill">{html.escape(pill_label)}</span>'
            f'<div class="result-title">{html.escape(str(pred))}</div>'
            f'<div class="result-conf">Tingkat Keyakinan (Confidence): {conf:.2f}%</div>'
            f"{img_html}"
            f'<div class="result-desc-box">{html.escape(DESKRIPSI_KATEGORI[pred])}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="sec-hdr">Probabilitas Kelas — {html.escape(nama_model)}</div>',
        unsafe_allow_html=True,
    )
    prob_df = (
        pd.DataFrame({"Kelas Hujan": kelas, "Probabilitas (%)": np.round(probs * 100, 2)})
        .set_index("Kelas Hujan")
        .reindex(Tampilan.URUTAN, fill_value=0.0)
        .reset_index()
    )
    render_table(
        prob_df,
        fmt_map={"Probabilitas (%)": "{:.2f}%"},
        bar_cols={"Probabilitas (%)": 100.0},
        col_widths=["28%", "72%"],
    )

elif halaman == "Evaluasi Model":
    st.markdown('<div class="page-title">Evaluasi &amp; Perbandingan Model Klasifikasi</div>', unsafe_allow_html=True)
    st.write("Hasil evaluasi empat algoritma klasifikasi pada data uji tahun 2025 (**LDA** ditetapkan sebagai model terbaik).")

    metric_cols = [c for c in ["Akurasi", "Presisi_Macro", "Recall_Macro", "F1_Macro", "ROC_AUC"] if c in tabel_ringkas.columns]
    ringkas_widths = ["30%", "14%", "14%", "14%", "14%", "14%"] if len(tabel_ringkas.columns) == 6 else None

    render_table(
        tabel_ringkas,
        fmt_map={c: "{:.4f}" for c in metric_cols},
        heat_cols=metric_cols,
        col_widths=ringkas_widths,
        highlight_first=True,
    )

    st.markdown('<div class="sec-hdr">Grafik Perbandingan Metrik Klasifikasi</div>', unsafe_allow_html=True)
    with st.container(border=True):
        data_plot = {}
        for nama_m, h in sistem["hasil"].items():
            data_plot[nama_m] = {
                "Akurasi": h["Akurasi"],
                "Presisi": h["Presisi_Macro"],
                "Recall": h["Recall_Macro"],
                "F1-Score": h["F1_Macro"],
                "ROC-AUC": h["ROC_AUC"] if h["ROC_AUC"] is not None else 0.0,
            }
        fig, ax = plt.subplots(figsize=(14, 5.8))
        fig.patch.set_facecolor("none")
        ax.set_facecolor("none")
        palette = ["#22D3EE", "#38BDF8", "#0284C7", "#6366F1", "#A5F3FC"]
        pd.DataFrame(data_plot).T.plot(kind="bar", ax=ax, rot=0, ylim=(0, 1.10), width=0.80, color=palette, edgecolor="none")
        for b in ax.containers:
            ax.bar_label(b, fmt="%.2f", fontsize=10.5, fontweight="bold", color="#FFFFFF", padding=4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#38BDF8")
        ax.spines["bottom"].set_color("#38BDF8")
        ax.tick_params(axis="x", colors="#FFFFFF", labelsize=12, pad=8)
        ax.tick_params(axis="y", colors="#E0F2FE", labelsize=11)
        for lbl in ax.get_xticklabels():
            lbl.set_fontweight("bold")
        ax.grid(axis="y", linestyle="--", alpha=0.22, color="#7DD3FC")
        ax.set_ylabel("Nilai", fontweight="bold", color="#BAE6FD", fontsize=12)
        ax.set_title("Perbandingan Kinerja Model Klasifikasi (Data Uji 2025)", fontweight="bold", color="#FFFFFF", fontsize=16, pad=16)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=5, frameon=False, labelcolor="#FFFFFF", fontsize=11.5)
        plt.subplots_adjust(bottom=0.23, top=0.90)
        st.pyplot(fig)

    st.markdown('<div class="sec-hdr">Confusion Matrix (4 Algoritma)</div>', unsafe_allow_html=True)
    with st.container(border=True):
        fig_cm, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
        fig_cm.patch.set_facecolor("none")
        for ax_cm, nama_m in zip(axes.ravel(), ["LDA", "Regresi Logistik Multinomial", "Gaussian Naive Bayes", "Random Forest"]):
            ax_cm.set_facecolor("#061B31")
            disp = ConfusionMatrixDisplay.from_predictions(
                sistem["y_test"],
                sistem["hasil"][nama_m]["y_pred"],
                labels=Tampilan.URUTAN,
                cmap=OCEAN_CMAP,
                colorbar=False,
                ax=ax_cm,
            )
            cm_vals = disp.confusion_matrix
            thresh = cm_vals.max() / 2.0 if cm_vals.max() > 0 else 1.0
            if disp.text_ is not None:
                for i in range(cm_vals.shape[0]):
                    for j in range(cm_vals.shape[1]):
                        val = cm_vals[i, j]
                        disp.text_[i, j].set_color("#021322" if val > thresh else "#FFFFFF")
                        disp.text_[i, j].set_fontsize(13)
                        disp.text_[i, j].set_fontweight("bold")
            for spine in ax_cm.spines.values():
                spine.set_color("#38BDF8")
                spine.set_alpha(0.45)
            ax_cm.set_title(nama_m, fontweight="bold", color="#FFFFFF", fontsize=14, pad=12)
            ax_cm.set_xlabel("Kelas Prediksi", fontweight="bold", color="#BAE6FD", fontsize=11.5)
            ax_cm.set_ylabel("Kelas Aktual", fontweight="bold", color="#BAE6FD", fontsize=11.5)
            ax_cm.tick_params(colors="#FFFFFF", axis="both", labelsize=10.5)
            ax_cm.tick_params(axis="x", rotation=16)
        plt.tight_layout(pad=2.5)
        st.pyplot(fig_cm)

    st.markdown('<div class="sec-hdr">Uji McNemar Antar Pasangan Model</div>', unsafe_allow_html=True)
    mcnemar_df = sistem["tabel_mcnemar"]
    mc_widths = ["22%", "22%", "14%", "14%", "12%", "16%"] if len(mcnemar_df.columns) == 6 else None
    render_table(mcnemar_df, badge_cols=["Kesimpulan"], col_widths=mc_widths)

    st.write("")
    tab_rf, tab_lr = st.tabs(["Tingkat Kepentingan Random Forest", "Odds Ratio Regresi Logistik"])
    with tab_rf:
        imp_df = sistem["imp_rf"]
        max_imp = float(pd.to_numeric(imp_df["Tingkat Kepentingan"], errors="coerce").max()) if "Tingkat Kepentingan" in imp_df.columns else 1.0
        rf_widths = ["11%", "43%", "46%"] if len(imp_df.columns) == 3 else None
        render_table(
            imp_df,
            fmt_map={"Tingkat Kepentingan": "{:.4f}"},
            bar_cols={"Tingkat Kepentingan": max_imp},
            col_widths=rf_widths,
        )
    with tab_lr:
        kat = st.selectbox("Pilih Kelas", list(sistem["odds_logreg"].keys()))
        lr_df = sistem["odds_logreg"][kat]
        render_table(
            lr_df,
            fmt_map={"Odds Ratio": "{:.4f}"},
            heat_cols=["Odds Ratio"],
        )

elif halaman == "Data Meteorologi":
    st.markdown('<div class="page-title">Data Meteorologi NASA POWER (2020–2025)</div>', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:17px;color:#E0F2FE;margin-bottom:18px;">'
        'Lokasi: Kecamatan Tarik, Sidoarjo (Lintang <span class="coord-chip">-7.46</span>, '
        'Bujur <span class="coord-chip">112.52</span>).'
        "</p>",
        unsafe_allow_html=True,
    )

    raw_path = "nasa_power_tarik_2020_2025.csv"
    if not os.path.exists(raw_path):
        raw_path = os.path.join("data", raw_path)
    df_raw = pd.read_csv(raw_path) if os.path.exists(raw_path) else None

    proc_path = "dataset_tarik_nasapower_t1_2020_2025.csv"
    if not os.path.exists(proc_path):
        proc_path = os.path.join("data", proc_path)

    dl1, dl2, dl3 = st.columns([1.4, 1.4, 1.2], gap="medium", vertical_alignment="bottom")
    with dl1:
        if os.path.exists(proc_path):
            with open(proc_path, "rb") as f:
                st.download_button(
                    "Unduh Dataset Siap Pakai (t+1)",
                    data=f.read(),
                    file_name="dataset_tarik_nasapower_t1_2020_2025.csv",
                    mime="text/csv",
                    use_container_width=True,
                    type="primary",
                )
    with dl2:
        if os.path.exists(raw_path):
            with open(raw_path, "rb") as f:
                st.download_button(
                    "Unduh Dataset Mentah NASA POWER",
                    data=f.read(),
                    file_name="nasa_power_tarik_2020_2025.csv",
                    mime="text/csv",
                    use_container_width=True,
                    type="secondary",
                )
    with dl3:
        jumlah_baris = st.selectbox(
            "Tampilkan Baris",
            [50, 100, 250, 500, "Semua"],
            index=1,
            label_visibility="collapsed",
            format_func=lambda x: f"Tampilkan Baris: {x}",
        )

    st.write("")
    tab1, tab2, tab3, tab4 = st.tabs([
        "Dataset Siap Pakai (t+1)",
        "Dataset Mentah NASA POWER",
        "Uji ANOVA (F-test)",
        "Cek Multikolinearitas (VIF)",
    ])
    with tab1:
        view_proc = df_all if jumlah_baris == "Semua" else df_all.tail(int(jumlah_baris))
        st.caption(f"Menampilkan {len(view_proc):,} dari {len(df_all):,} baris observasi.")
        st.dataframe(view_proc, use_container_width=True, hide_index=True)
    with tab2:
        if df_raw is not None:
            view_raw = df_raw if jumlah_baris == "Semua" else df_raw.tail(int(jumlah_baris))
            st.caption(f"Menampilkan {len(view_raw):,} dari {len(df_raw):,} baris observasi mentah.")
            st.dataframe(view_raw, use_container_width=True, hide_index=True)
        else:
            st.warning("File nasa_power_tarik_2020_2025.csv tidak ditemukan.")
    with tab3:
        render_table(sistem["tabel_anova"], badge_cols=["Keputusan"])
    with tab4:
        render_table(sistem["vif_hasil"], badge_cols=["Tingkat Kemiripan"])

elif halaman == "Info Kelas":
    st.markdown('<div class="page-title">Definisi Kelas Hujan &amp; Fitur Klasifikasi</div>', unsafe_allow_html=True)
    st.write("Ambang batas label kelas target curah hujan harian berikutnya (t+1) serta penjelasan fitur meteorologi (hari t).")
    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Tidak Hujan", "< 0,5 mm", "Langit cerah / berawan")
    with c2:
        kpi_card("Hujan Ringan", "0,5 – < 20 mm", "Gerimis / hujan tipis")
    with c3:
        kpi_card("Hujan Sedang", "20 – 50 mm", "Waspada genangan lokal")
    with c4:
        kpi_card("Hujan Lebat", "> 50 mm", "Siaga angin & banjir")

    st.markdown('<div class="sec-hdr">Penjelasan Fitur Prediktor (Hari t)</div>', unsafe_allow_html=True)
    params = [
        ("T2M, T2M_MAX, T2M_MIN (°C)", "Suhu udara rata-rata, maksimum, dan minimum pada ketinggian 2 meter yang memengaruhi penguapan dan konveksi."),
        ("RH2M (%)", "Kelembapan relatif udara; semakin tinggi nilainya, semakin dekat atmosfer ke titik jenuh pembentukan awan hujan."),
        ("WS2M (m/s) & WD2M (°)", "Kecepatan dan arah angin permukaan (ditransformasikan ke komponen sin dan cos) untuk menangkap suplai massa udara lembap."),
        ("ALLSKY_SFC_SW_DWN", "Radiasi gelombang pendek permukaan yang mengontrol pemanasan diurnal dan pemicu awan hujan sore/malam."),
        ("PS (kPa)", "Tekanan permukaan atmosfer; penurunan tekanan sering berasosiasi dengan sistem awan konvektif yang lebih aktif."),
    ]
    for nama, ket in params:
        st.markdown(
            f'<div class="param-box"><div class="param-name">{nama}</div><div class="param-desc">{ket}</div></div>',
            unsafe_allow_html=True,
        )
