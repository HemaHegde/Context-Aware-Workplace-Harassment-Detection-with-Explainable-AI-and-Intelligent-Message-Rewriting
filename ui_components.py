"""
UI helper components for the Workplace Harassment Detection Streamlit app.
Generates HTML snippets for score displays, badges, SHAP rendering, etc.
"""

import math


def circular_score_svg(score: float, size: int = 130) -> str:
    """Generate an SVG circular progress indicator."""
    center = size / 2
    radius = (size / 2) - 10
    circumference = 2 * math.pi * radius
    offset = circumference * (1 - score)

    if score < 0.3:
        color = "#10b981"
        trail = "rgba(16,185,129,0.15)"
    elif score <= 0.6:
        color = "#f59e0b"
        trail = "rgba(245,158,11,0.15)"
    else:
        color = "#ef4444"
        trail = "rgba(239,68,68,0.15)"

    return f"""
    <div class="circular-score">
      <svg width="{size}" height="{size}" viewBox="0 0 {size} {size}">
        <circle cx="{center}" cy="{center}" r="{radius}"
          fill="none" stroke="{trail}" stroke-width="8"/>
        <circle cx="{center}" cy="{center}" r="{radius}"
          fill="none" stroke="{color}" stroke-width="8"
          stroke-linecap="round"
          stroke-dasharray="{circumference}"
          stroke-dashoffset="{offset}"
          transform="rotate(-90 {center} {center})"
          style="transition: stroke-dashoffset 1.2s cubic-bezier(0.4,0,0.2,1);"/>
        <text x="{center}" y="{center - 8}"
          text-anchor="middle" fill="{color}"
          font-size="1.6rem" font-weight="800"
          font-family="Inter, sans-serif">{score:.3f}</text>
        <text x="{center}" y="{center + 14}"
          text-anchor="middle" fill="#94a3b8"
          font-size="0.65rem" font-weight="500"
          font-family="Inter, sans-serif">RISK SCORE</text>
      </svg>
    </div>
    """


def score_color(score: float) -> str:
    if score < 0.3:
        return "#10b981"
    elif score <= 0.6:
        return "#f59e0b"
    return "#ef4444"


def score_gradient(score: float) -> str:
    if score < 0.3:
        return "linear-gradient(90deg, #10b981, #34d399)"
    elif score <= 0.6:
        return "linear-gradient(90deg, #f59e0b, #fbbf24)"
    return "linear-gradient(90deg, #ef4444, #f87171)"


def decision_badge_html(decision) -> str:
    badge_cls = f"badge-{decision.decision.lower()}"
    emoji_map = {"ALLOW": "&#x2705;", "WARN": "&#x26A0;&#xFE0F;", "BLOCK": "&#x1F6AB;"}
    emoji = emoji_map.get(decision.decision, "")
    return f"""
    <div class="decision-container">
      <span class="decision-badge {badge_cls}">
        {emoji} {decision.decision}
      </span>
      <p class="decision-desc">{decision.description}</p>
    </div>
    """


def intent_bars_html(intent_probs, intent_id2label, intent_labels) -> str:
    colors = {
        "neutral": "#10b981",
        "harassment": "#ef4444",
        "sarcasm": "#f59e0b",
        "passive_aggressive": "#f97316",
    }
    icons = {
        "neutral": "&#x1F7E2;",
        "harassment": "&#x1F534;",
        "sarcasm": "&#x1F7E1;",
        "passive_aggressive": "&#x1F7E0;",
    }
    rows = []
    for i in range(len(intent_labels)):
        label = intent_id2label[i]
        prob = float(intent_probs[i])
        color = colors.get(label, "#6366f1")
        icon = icons.get(label, "")
        display = label.replace("_", " ").title()
        rows.append(f"""
        <div class="intent-bar-row">
          <span class="intent-bar-label">{icon} {display}</span>
          <div class="intent-bar-track">
            <div class="intent-bar-fill" style="width:{prob*100:.1f}%; background:{color};"></div>
          </div>
          <span class="intent-bar-value">{prob:.1%}</span>
        </div>""")
    return "\n".join(rows)


def top_features_html(features) -> str:
    if not features:
        return ""
    chips = []
    for token, value in features[:8]:
        if abs(value) < 0.05:
            # Small values (including all-zero safe sentences) → neutral grey
            chips.append(
                f'<span class="token-chip token-chip-neutral">'
                f'<span class="chip-dot dot-neutral"></span>{token} <small>({value:+.3f})</small></span>'
            )
        elif value > 0:
            chips.append(
                f'<span class="token-chip token-chip-toxic">'
                f'<span class="chip-dot dot-toxic"></span>{token} <small>({value:+.3f})</small></span>'
            )
        else:
            chips.append(
                f'<span class="token-chip token-chip-safe">'
                f'<span class="chip-dot dot-safe"></span>{token} <small>({value:+.3f})</small></span>'
            )
    return '<div style="margin-top:0.8rem;">' + " ".join(chips) + "</div>"


def shap_legend_html() -> str:
    return """
    <div class="shap-legend">
      <span><span class="legend-dot" style="background:#ef4444;"></span> Toxic contribution</span>
      <span><span class="legend-dot" style="background:#10b981;"></span> Safe contribution</span>
      <span><span class="legend-dot" style="background:#94a3b8;"></span> Neutral</span>
    </div>
    """
