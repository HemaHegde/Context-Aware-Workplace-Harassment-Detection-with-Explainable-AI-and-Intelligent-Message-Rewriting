"""
CSS Styles for the Workplace Harassment Detection UI.
Provides get_css(dark_mode) to return theme-appropriate styles.
"""


def get_css(dark_mode: bool = False) -> str:
    if dark_mode:
        bg = "#0f1117"
        bg2 = "#1a1c2e"
        card_bg = "rgba(255,255,255,0.04)"
        card_border = "rgba(255,255,255,0.08)"
        text_primary = "#e2e8f0"
        text_secondary = "#8892b0"
        input_bg = "rgba(255,255,255,0.06)"
        input_border = "rgba(255,255,255,0.12)"
        shadow = "0 4px 24px rgba(0,0,0,0.3)"
        header_bg = "linear-gradient(135deg, #1a1c2e 0%, #2d1b69 100%)"
    else:
        bg = "#F5F7FA"
        bg2 = "#FFFFFF"
        card_bg = "#FFFFFF"
        card_border = "rgba(0,0,0,0.06)"
        text_primary = "#1a202c"
        text_secondary = "#64748b"
        input_bg = "#FFFFFF"
        input_border = "#e2e8f0"
        shadow = "0 4px 24px rgba(0,0,0,0.06)"
        header_bg = "linear-gradient(135deg, #667eea 0%, #764ba2 100%)"

    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    .stApp {{
        background: {bg};
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    /* Hide defaults */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}
    .stDeployButton {{display: none;}}

    /* Header Banner */
    .header-banner {{
        background: {header_bg};
        border-radius: 20px;
        padding: 2.5rem 2rem;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(102,126,234,0.25);
        position: relative;
        overflow: hidden;
    }}
    .header-banner::before {{
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.08) 0%, transparent 60%);
        animation: shimmer 8s ease-in-out infinite;
    }}
    @keyframes shimmer {{
        0%, 100% {{ transform: translate(0, 0); }}
        50% {{ transform: translate(10%, 10%); }}
    }}
    .header-title {{
        font-size: 2.2rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0;
        position: relative;
        letter-spacing: -0.5px;
    }}
    .header-subtitle {{
        font-size: 1rem;
        color: rgba(255,255,255,0.8);
        margin-top: 0.5rem;
        position: relative;
        font-weight: 400;
    }}

    /* Section Headers */
    .section-header {{
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin: 1.8rem 0 1rem;
        padding-bottom: 0.6rem;
        border-bottom: 2px solid {card_border};
    }}
    .section-header h3 {{
        margin: 0;
        font-size: 1.15rem;
        font-weight: 700;
        color: {text_primary};
    }}
    .section-icon {{
        font-size: 1.3rem;
    }}

    /* Cards */
    .ui-card {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: {shadow};
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }}
    .ui-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    }}

    /* Score Card */
    .score-card {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 16px;
        padding: 1.2rem;
        box-shadow: {shadow};
        text-align: center;
        transition: transform 0.2s ease;
    }}
    .score-card:hover {{
        transform: translateY(-2px);
    }}
    .score-card-label {{
        font-size: 0.75rem;
        font-weight: 600;
        color: {text_secondary};
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-bottom: 0.6rem;
    }}
    .score-card-value {{
        font-size: 1.8rem;
        font-weight: 800;
    }}
    .score-card-sub {{
        font-size: 0.8rem;
        color: {text_secondary};
        margin-top: 0.3rem;
    }}

    /* Progress bar */
    .progress-track {{
        background: {"rgba(255,255,255,0.08)" if dark_mode else "#f1f5f9"};
        border-radius: 10px;
        height: 10px;
        margin-top: 0.8rem;
        overflow: hidden;
    }}
    .progress-fill {{
        height: 100%;
        border-radius: 10px;
        transition: width 1.2s cubic-bezier(0.4, 0, 0.2, 1);
    }}

    /* Decision Badge */
    .decision-container {{
        text-align: center;
        padding: 1.5rem;
    }}
    .decision-badge {{
        display: inline-block;
        padding: 0.7rem 2.5rem;
        border-radius: 50px;
        font-weight: 800;
        font-size: 1.3rem;
        letter-spacing: 3px;
        animation: badgePop 0.5s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }}
    @keyframes badgePop {{
        0% {{ transform: scale(0.5); opacity: 0; }}
        100% {{ transform: scale(1); opacity: 1; }}
    }}
    .badge-allow {{
        background: linear-gradient(135deg, #10b981, #34d399);
        color: #fff;
        box-shadow: 0 4px 20px rgba(16,185,129,0.35);
    }}
    .badge-warn {{
        background: linear-gradient(135deg, #f59e0b, #fbbf24);
        color: #fff;
        box-shadow: 0 4px 20px rgba(245,158,11,0.35);
    }}
    .badge-block {{
        background: linear-gradient(135deg, #ef4444, #f87171);
        color: #fff;
        box-shadow: 0 4px 20px rgba(239,68,68,0.35);
    }}
    .decision-desc {{
        color: {text_secondary};
        margin-top: 0.6rem;
        font-size: 0.9rem;
    }}

    /* Rewrite Card */
    .rewrite-card {{
        background: {"rgba(99,102,241,0.08)" if dark_mode else "linear-gradient(135deg, #f0f4ff 0%, #e8f0fe 100%)"};
        border: 1px solid {"rgba(99,102,241,0.2)" if dark_mode else "rgba(99,102,241,0.15)"};
        border-radius: 16px;
        padding: 1.5rem;
        margin-top: 0.5rem;
    }}
    .rewrite-label {{
        font-size: 0.8rem;
        font-weight: 600;
        color: #6366f1;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.8rem;
    }}
    .rewrite-text {{
        color: {text_primary};
        font-size: 1rem;
        line-height: 1.7;
    }}

    /* SHAP Container */
    .shap-card {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: {shadow};
    }}
    .shap-tokens {{
        line-height: 2.4;
        font-size: 1.05rem;
        padding: 1rem;
        background: {"rgba(0,0,0,0.2)" if dark_mode else "#fafbfc"};
        border-radius: 12px;
        margin: 0.8rem 0;
    }}
    .shap-legend {{
        display: flex;
        gap: 1.5rem;
        align-items: center;
        padding: 0.8rem 0;
        font-size: 0.8rem;
        color: {text_secondary};
    }}
    .legend-dot {{
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        margin-right: 4px;
        vertical-align: middle;
    }}

    /* Example Buttons in Sidebar */
    .example-btn {{
        background: {"rgba(255,255,255,0.05)" if dark_mode else "#f8fafc"};
        border: 1px solid {card_border};
        border-radius: 10px;
        padding: 0.7rem 1rem;
        margin: 0.3rem 0;
        cursor: pointer;
        transition: all 0.2s;
        font-size: 0.85rem;
        color: {text_primary};
    }}
    .example-btn:hover {{
        background: {"rgba(99,102,241,0.15)" if dark_mode else "#eef2ff"};
        border-color: #6366f1;
    }}

    /* Circular Score */
    .circular-score {{
        display: flex;
        justify-content: center;
        align-items: center;
        margin: 0.5rem auto;
    }}
    .circular-score svg {{
        filter: drop-shadow(0 2px 8px rgba(0,0,0,0.1));
    }}

    /* Intent bars */
    .intent-bar-row {{
        display: flex;
        align-items: center;
        gap: 0.8rem;
        margin: 0.4rem 0;
    }}
    .intent-bar-label {{
        font-size: 0.82rem;
        color: {text_secondary};
        min-width: 110px;
        text-align: right;
    }}
    .intent-bar-track {{
        flex: 1;
        height: 8px;
        background: {"rgba(255,255,255,0.08)" if dark_mode else "#f1f5f9"};
        border-radius: 4px;
        overflow: hidden;
    }}
    .intent-bar-fill {{
        height: 100%;
        border-radius: 4px;
        transition: width 1s ease;
    }}
    .intent-bar-value {{
        font-size: 0.82rem;
        font-weight: 600;
        color: {text_primary};
        min-width: 42px;
    }}

    /* Char counter */
    .char-counter {{
        text-align: right;
        font-size: 0.78rem;
        color: {text_secondary};
        margin-top: -0.5rem;
        margin-bottom: 0.5rem;
    }}

    /* Token chip for top features */
    .token-chip {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.35rem 0.7rem;
        border-radius: 8px;
        font-size: 0.82rem;
        font-weight: 500;
        margin: 0.2rem;
    }}
    .token-chip-toxic {{
        background: rgba(239,68,68,0.1);
        color: #dc2626;
        border: 1px solid rgba(239,68,68,0.2);
    }}
    .token-chip-safe {{
        background: rgba(16,185,129,0.1);
        color: #059669;
        border: 1px solid rgba(16,185,129,0.2);
    }}
    .token-chip-neutral {{
        background: rgba(148,163,184,0.15);
        color: #94a3b8;
        border: 1px solid rgba(148,163,184,0.25);
    }}
    .chip-dot {{
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        flex-shrink: 0;
    }}
    .dot-toxic {{
        background: #ef4444;
        box-shadow: 0 0 4px rgba(239,68,68,0.5);
    }}
    .dot-safe {{
        background: #10b981;
        box-shadow: 0 0 4px rgba(16,185,129,0.5);
    }}
    .dot-neutral {{
        background: #94a3b8;
    }}

    /* Footer */
    .app-footer {{
        text-align: center;
        padding: 2rem 0 1rem;
        font-size: 0.78rem;
        color: {text_secondary};
        border-top: 1px solid {card_border};
        margin-top: 3rem;
    }}

    /* Tooltip */
    .info-tooltip {{
        display: inline-block;
        cursor: help;
        color: {text_secondary};
        font-size: 0.75rem;
        margin-left: 0.3rem;
    }}

    /* Streamlit overrides */
    .stTextArea > div > div > textarea {{
        background: {input_bg} !important;
        border: 2px solid {input_border} !important;
        border-radius: 12px !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.95rem !important;
        color: {text_primary} !important;
        transition: border-color 0.2s !important;
    }}
    .stTextArea > div > div > textarea:focus {{
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 3px rgba(99,102,241,0.1) !important;
    }}
    .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(102,126,234,0.3) !important;
    }}
    .stButton > button[kind="primary"]:hover {{
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(102,126,234,0.4) !important;
    }}
    div[data-testid="stExpander"] {{
        background: {card_bg};
        border: 1px solid {card_border};
        border-radius: 16px;
        box-shadow: {shadow};
    }}
    </style>
    """
