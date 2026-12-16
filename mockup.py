"""Toulouse 2024 Participatory Budget — interactive civic research app.

Run from the project root:
    streamlit run mockup.py

Uses the cleaned dataset (clean_data.py), official INSEE / Toulouse Métropole
district populations, and the district-first analysis
(src/task3_district_vs_citywide.py).
"""
import base64
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import statsmodels.formula.api as smf
import streamlit as st
from scipy import stats

from clean_data import load_cleaned_csvs
from src.task3_district_vs_citywide import allocate_district_quota, run_greedy

ROOT = Path(__file__).parent
DISTRICT_POP_CSV = ROOT / "data" / "cleaned" / "district_population.csv"
TOULOUSE_POP_2024 = 504_078  # Official INSEE municipal legal population in force in 2024

st.set_page_config(
    page_title="Who wins Toulouse’s €8 million?",
    page_icon=":material/location_city:",
    layout="wide",
)
st.logo(str(ROOT / "static" / "miage_logo.png"), size="large")

# ---------------- Poster palette (Toulouse, "La Ville Rose") ----------------
# One-line definition of quality:
# "Reads like a sunlit Toulouse exhibition board written with Apple’s clarity —
# anyone grasps the €8M story in three minutes and can test every rule in one click."
#
# Calculated WCAG 2.2 AA contrast on canvas (#FAF6F0):
#   TEXT 15.4:1 | MUTED 6.7:1 | TERRACOTTA 5.8:1 (6.2:1 w/ white) | OCHRE 5.4:1
#   FOREST 6.2:1 | PLUM 6.9:1 | SLATE 6.5:1 | MOSS 5.2:1 | NOT_BUILT 3.6:1 (UI)
TEXT = "#241D1A"
LEDE = "#4A3E38"
MUTED = "#61554E"
BG = "#FAF6F0"
SURFACE = "#F2EAE0"
CARD = "#FFFFFF"
BORDER = "#DDD2C5"
LINE = "#8A7D75"
GRID = "#E6DDD2"

TERRACOTTA = "#AE3821"  # Primary accent: current rule, main action, active brick
OCHRE = "#8A5C16"       # Poster 01: overview data and cost groups
FOREST = "#2B6845"      # Poster 03: funded projects, district-first, real ballots
PLUM = "#5A4A8F"        # Poster 04: focus ring, combined model
SLATE = "#3F5C73"       # Secondary category tone
MOSS = "#5D6E2E"        # Secondary category tone
NOT_BUILT = "#8C7E75"   # Unfunded dots and baseline reference bars
SWIPE_BG = "#F4D6CC"    # Flat terracotta wash behind takeaway figures (12.1:1 w/ TEXT)

HERO_BLUSH = "#F4DBD4"  # Poster top header blush (12.6:1 w/ TEXT)
HERO_TERRA = "#F6DFD8"  # Poster 02 terracotta tint (13.0:1 w/ TEXT)
HERO_PLUM = "#EAE6F5"   # Poster 04 plum tint (13.5:1 w/ TEXT)
HERO_SAGE = "#E3F0E7"   # Poster 03 forest sage tint (14.1:1 w/ TEXT)
SKYLINE_PINK = "#DC9483"

THEME_COLORS = [FOREST, TERRACOTTA, PLUM, OCHRE, SLATE, MOSS]

@st.cache_resource(show_spinner=False)
def _load_static_assets() -> tuple[str, str]:
    sky = base64.b64encode((ROOT / "static" / "toulouse-skyline.svg").read_bytes()).decode("ascii")
    logo = base64.b64encode((ROOT / "static" / "miage_logo.png").read_bytes()).decode("ascii")
    return sky, logo


SKYLINE_B64, MIAGE_LOGO_B64 = _load_static_assets()

# Minimal Apple-grade editorial polish & browser surfaces (all core theme colors,
# self-hosted fonts, radii, and page padding live natively in .streamlit/config.toml).
st.html(f"""
<style>
::selection {{ background: {SWIPE_BG}; color: {TEXT}; }}
html {{ caret-color: {TERRACOTTA}; }}
::-webkit-scrollbar {{ width: 8px; height: 8px; }}
::-webkit-scrollbar-track {{ background: {BG}; }}
::-webkit-scrollbar-thumb {{ background: {BORDER}; border-radius: 999px; }}
::-webkit-scrollbar-thumb:hover {{ background: {LINE}; }}
a {{ text-underline-offset: 0.2em; }}
[data-testid='stMainBlockContainer'] {{ max-width: 1080px; }}
[data-testid='stMarkdownContainer'] p,
[data-testid='stMarkdownContainer'] li {{
    max-width: 66ch;
    line-height: 1.55;
    text-wrap: pretty;
}}
h1, h2, h3 {{ text-wrap: balance; letter-spacing: -0.02em; }}
h2 {{ margin-top: 2.25rem !important; margin-bottom: 0.4rem !important; }}
[data-testid='stMetric'] {{
    background: {CARD};
    box-shadow: 0 2px 6px rgba(36, 29, 26, 0.04);
    text-align: center;
}}
[data-testid='stMetric'] > div {{
    display: flex;
    flex-direction: column;
    align-items: center;
}}
[data-testid='stMetricLabel'] {{
    width: 100% !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    gap: 0.25rem;
}}
[data-testid='stMetricLabel'] [data-testid='stMarkdownContainer'],
[data-testid='stMetricLabel'] p {{
    width: auto !important;
    text-align: center !important;
}}
[data-testid='stMetricValue'],
[data-testid='stMetricValue'] > div {{
    width: 100% !important;
    justify-content: center !important;
    text-align: center !important;
}}
[data-testid='stMetricDelta'] {{
    justify-content: center !important;
    margin-left: auto !important;
    margin-right: auto !important;
}}
[data-testid='stMetricValue'] {{
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
}}
[data-testid='stSliderThumbValue'] {{ width: max-content !important; white-space: nowrap !important; }}
/* Creative in-text highlight (Unvibe Rule 3): flat terracotta-brick wash on takeaway numbers */
[data-testid='stAlertContentSuccess'] p strong {{
    background: {SWIPE_BG};
    color: {TEXT};
    padding: 0.05em 0.32em;
    border-radius: 4px;
    font-weight: 700;
}}
.chapter-hero {{
    border-radius: 20px;
    padding: 2.25rem 2.25rem 1.85rem;
    margin: 0 0 1.75rem;
    overflow: hidden;
    position: relative;
}}
.chapter-hero.has-skyline {{
    padding: 2.35rem 2.35rem 4.15rem;
    min-height: 295px;
}}
.chapter-hero.has-skyline .hero-copy {{
    position: relative;
    z-index: 2;
    max-width: 53%;
}}
.chapter-hero h1 {{
    font-family: 'Young Serif', Georgia, serif;
    font-weight: 400;
    font-size: clamp(2.1rem, 4.2vw, 3.15rem);
    line-height: 1.06;
    letter-spacing: -0.02em;
    color: {TEXT};
    margin: 0 0 0.85rem;
    max-width: 18ch;
    text-wrap: balance;
}}
.chapter-hero h1 .hero-accent {{ color: {TERRACOTTA}; }}
.chapter-hero p.hero-lede {{
    font-family: 'Figtree', sans-serif;
    font-size: 1.15rem;
    line-height: 1.5;
    color: {LEDE};
    max-width: 56ch;
    margin: 0;
    text-wrap: pretty;
}}
.chapter-hero .skyline-wrap {{
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 215px;
    z-index: 1;
    pointer-events: none;
    background: url('data:image/svg+xml;base64,{SKYLINE_B64}') right bottom / 100% 215px no-repeat;
}}
[data-testid='stLogo'] {{
    border-radius: 6px;
}}
.app-footer {{
    margin: 2rem 0 0;
    background: {TEXT};
    border-radius: 16px;
    padding: 1.25rem 1.6rem;
    color: #E6DDD2;
    text-align: left;
}}
.footer-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.15rem 2rem;
    flex-wrap: wrap;
}}
.footer-brand {{
    display: flex;
    align-items: center;
    gap: 0.85rem;
    flex-shrink: 0;
}}
.footer-logo {{
    width: 54px;
    height: 54px;
    border-radius: 8px;
    object-fit: cover;
    display: block;
    flex-shrink: 0;
}}
.footer-program {{
    font-family: 'Young Serif', Georgia, serif;
    font-size: 1rem;
    color: {BG};
    margin: 0 0 0.15rem;
    line-height: 1.2;
}}
.footer-org {{
    font-size: 0.8rem;
    color: #C9BEB3;
    margin: 0;
    line-height: 1.3;
}}
.footer-meta {{
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
    max-width: 62ch;
}}
.footer-line {{
    font-size: 0.85rem;
    line-height: 1.45;
    color: {BG};
    margin: 0;
}}
.footer-line.muted {{
    font-size: 0.8rem;
    color: #C9BEB3;
}}
.footer-line strong {{
    color: #F2A795;
    font-weight: 600;
}}
/* Mobile app bottom tab bar (hidden on desktop; pinned to viewport bottom on mobile) */
.st-key-mobile_bottom_nav {{
    display: none !important;
}}
.bricks {{
    display: flex;
    gap: 5px;
    margin: 0.5rem 0 0.35rem;
}}
.bricks span {{
    flex: 1;
    height: 10px;
    border-radius: 2px;
    background: {TERRACOTTA};
    transition: opacity 180ms ease;
}}
.bricks span.todo {{
    background: transparent;
    border: 1.5px solid {LINE};
}}
.bricks span.now {{
    box-shadow: 0 0 0 2px {SURFACE}, 0 0 0 3.5px {TERRACOTTA};
}}
button:focus-visible, [role='radio']:focus-visible, input:focus-visible {{
    outline: 3px solid {PLUM} !important;
    outline-offset: 2px;
}}
@media (max-width: 760px) {{
    .chapter-hero {{
        padding: 1.5rem 1.25rem 1.4rem;
        border-radius: 16px;
        text-align: center;
    }}
    .chapter-hero h1,
    .chapter-hero p.hero-lede {{
        margin-left: auto;
        margin-right: auto;
    }}
    .chapter-hero.has-skyline {{ padding: 1.5rem 1.25rem 0; min-height: auto; }}
    .chapter-hero.has-skyline .hero-copy {{ max-width: 100%; }}
    .chapter-hero .skyline-wrap {{
        position: relative;
        margin: 0.85rem -1.25rem 0;
        height: 118px;
        background-position: right bottom;
        background-size: auto 118px;
    }}
    .app-footer {{
        border-radius: 14px;
        padding: 1.15rem 1.2rem;
        text-align: left;
    }}
    .footer-row {{
        flex-direction: column;
        align-items: flex-start;
        gap: 0.85rem;
    }}
    .footer-logo {{
        width: 46px;
        height: 46px;
    }}
    [data-testid='stMainBlockContainer'] {{
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        padding-bottom: 6.25rem !important;
    }}
    [data-testid='stElementContainer']:has([data-testid='stButtonGroup']),
    [data-testid='stElementContainer']:has([data-testid='stButtonGroup']) > div {{
        width: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
    }}
    [data-testid='stElementContainer']:has([data-testid='stButtonGroup']) [data-testid='stWidgetLabel'] {{
        justify-content: center !important;
        text-align: center !important;
        width: 100% !important;
    }}
    [data-testid='stElementContainer']:has([data-testid='stButtonGroup']) [data-testid='stWidgetLabel'] p {{
        text-align: center !important;
    }}
    [data-testid='stButtonGroup'] {{
        width: fit-content !important;
        margin-left: auto !important;
        margin-right: auto !important;
    }}
    [data-testid='stButtonGroup'] [role='radiogroup'] {{
        justify-content: center !important;
        margin-left: auto !important;
        margin-right: auto !important;
    }}
    .st-key-mobile_bottom_nav {{
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        align-items: stretch !important;
        justify-content: space-between !important;
        gap: 0.25rem !important;
        position: fixed !important;
        left: 0;
        right: 0;
        bottom: 0;
        z-index: 99999;
        width: 100% !important;
        margin: 0 !important;
        padding: 0.4rem 0.5rem calc(0.45rem + env(safe-area-inset-bottom, 0px)) !important;
        background: rgba(250, 246, 240, 0.95) !important;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border-top: 1px solid {BORDER} !important;
        box-shadow: 0 -4px 18px rgba(36, 29, 26, 0.08);
    }}
    .st-key-mobile_bottom_nav > * {{
        flex: 1 1 0 !important;
        min-width: 0 !important;
        width: auto !important;
    }}
    .st-key-mobile_bottom_nav [data-testid='stButton'] {{
        width: 100% !important;
    }}
    .st-key-mobile_bottom_nav button {{
        width: 100% !important;
        min-height: 54px !important;
        padding: 0.32rem 0.1rem !important;
        border-radius: 12px !important;
        border: none !important;
        box-shadow: none !important;
        background: transparent !important;
        color: {MUTED} !important;
    }}
    .st-key-mobile_bottom_nav button span[data-has-shortcut] {{
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 2px !important;
        width: 100% !important;
    }}
    .st-key-mobile_bottom_nav button[data-testid='stBaseButton-primary'] {{
        background: {SWIPE_BG} !important;
        color: #8E2A16 !important;
    }}
    .st-key-mobile_bottom_nav button[data-testid='stBaseButton-primary'] p {{
        font-weight: 700 !important;
        color: #8E2A16 !important;
    }}
    .st-key-mobile_bottom_nav button [data-testid='stIconMaterial'] {{
        font-size: 1.25rem !important;
        line-height: 1 !important;
        margin: 0 !important;
    }}
    .st-key-mobile_bottom_nav button [data-testid='stMarkdownContainer'] {{
        width: auto !important;
        max-width: 100% !important;
    }}
    .st-key-mobile_bottom_nav button [data-testid='stMarkdownContainer'] p {{
        font-size: 0.68rem !important;
        line-height: 1.15 !important;
        margin: 0 !important;
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: clip !important;
        max-width: none !important;
    }}
}}
@media (prefers-reduced-motion: reduce) {{
    * {{ transition: none !important; animation: none !important; }}
}}
</style>
""")

SKYLINE_HTML = '<div class="skyline-wrap" aria-hidden="true"></div>'


def chapter_hero(title_html: str, lede: str, bg_tint: str, skyline: bool = False) -> None:
    """Render an Apple-style editorial chapter hero tinted from the Toulouse poster."""
    cls = "chapter-hero has-skyline" if skyline else "chapter-hero"
    sky = SKYLINE_HTML if skyline else ""
    st.html(
        f'<section class="{cls}" style="background:{bg_tint};">'
        f'<div class="hero-copy"><h1>{title_html}</h1>'
        f'<p class="hero-lede">{lede}</p></div>'
        f"{sky}</section>"
    )

# ---------------- Shared Plotly template ----------------
pio.templates["toulouse"] = go.layout.Template(
    layout=dict(
        font=dict(family="Figtree, sans-serif", size=13, color=TEXT),
        title=dict(font=dict(family="Young Serif, Georgia, serif", size=17, color=TEXT), x=0, y=0.98),
        colorway=[OCHRE],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, linecolor=LINE, ticks="outside", tickcolor=LINE, automargin=True),
        yaxis=dict(gridcolor=GRID, zeroline=False, automargin=True),
        legend=dict(title=dict(text=""), orientation="h", y=1.02, yanchor="bottom", x=0, xanchor="left"),
        hoverlabel=dict(bgcolor=CARD, bordercolor=LINE, font=dict(family="Figtree, sans-serif", color=TEXT)),
        margin=dict(t=76, l=8, r=16, b=32),
        bargap=0.28,
    )
)
pio.templates.default = "simple_white+toulouse"
PLOT_CONFIG = {"displayModeBar": False}

# ---------------- Plain-language rule labels (Task 3) ----------------
CUR = "Citywide"
PROP = "District-first"
STRICT = "Strict €400k"
NAMES = {
    CUR: "Current rule (citywide)",
    STRICT: "Strict €400k per district",
    PROP: "€400k per district + leftovers",
}
RULE_COLORS = {
    NAMES[CUR]: TERRACOTTA,
    NAMES[STRICT]: OCHRE,
    NAMES[PROP]: FOREST,
}
SHORT_THEMES = {
    "Urban nature and biodiversity": "Urban nature",
    "Sustainable mobility and transport": "Mobility",
    "Quality of life": "Quality of life",
    "Energy and buildings": "Energy & buildings",
    "Climate change adaptation": "Climate adaptation",
    "Responsible consumption and circular economy": "Circular economy",
}


def pts(delta: float) -> str:
    """Format a percentage-point shift cleanly without '-0'."""
    v = round(delta * 100)
    return "No change" if v == 0 else f"{v:+d} pts"


def eur(amount: float) -> str:
    """Format euros concisely for labels and metrics."""
    sign = "−" if amount < 0 else ""
    a = abs(amount)
    if a >= 1e6:
        val = a / 1e6
        s = f"€{val:.0f}M" if abs(val - round(val)) < 0.05 else f"€{val:.1f}M"
    elif a >= 1e3:
        s = f"€{a / 1e3:,.0f}k"
    else:
        s = f"€{a:,.0f}"
    return f"{sign}{s}"


def money_axis(fig: go.Figure) -> go.Figure:
    """Replace scientific log-scale ticks with plain euro labels."""
    return fig.update_xaxes(
        tickvals=[250, 1000, 10_000, 100_000, 250_000],
        ticktext=["€250", "€1k", "€10k", "€100k", "€250k"],
    )


def evenness_from_counts(counts: np.ndarray) -> float:
    """Return 1 - Gini of funded picks per voter (100% means every voter gets the same count)."""
    n = len(counts)
    gini = (2 * np.arange(1, n + 1) - n - 1) @ np.sort(counts) / (n * counts.sum())
    return float(1 - gini)


def summarize_rule(projects: pd.DataFrame, budget: float, matrix: pd.DataFrame, funded_ids: set[str]) -> tuple[dict, pd.Series]:
    """Evaluate one allocation rule on all voter, district, and budget metrics."""
    sel = projects[projects["project_id"].isin(funded_ids)]
    spent = float(sel["cost"].sum())
    counts = matrix[list(funded_ids)].sum(axis=1).to_numpy(dtype=int)
    dist_counts = pd.Series(counts).value_counts().reindex([0, 1, 2, 3], fill_value=0)
    approvals = int(counts.sum())
    metrics = {
        "Projects": len(sel),
        "Districts": int(sel["district_number"].nunique()),
        "Spent (€)": spent,
        "Unspent (€)": budget - spent,
        "Approvals": approvals,
        "At least 1 pick": float((counts >= 1).mean()),
        "All 3 picks": float((counts == 3).mean()),
        "No picks": float((counts == 0).mean()),
        "Zero voters": int((counts == 0).sum()),
        "All 3 voters": int((counts == 3).sum()),
        "Avg picks": float(counts.mean()),
        "Evenness": evenness_from_counts(counts),
        "Cost per vote": spent / approvals if approvals else 0.0,
    }
    return metrics, dist_counts


@st.cache_data
def load():
    projects, ballots, _, matrix, meta = load_cleaned_csvs()
    budget = float(meta["budget"])
    district_pop = pd.read_csv(DISTRICT_POP_CSV)

    rule_sets = {
        CUR: run_greedy(projects, budget),
        STRICT: allocate_district_quota(projects, budget, rollover=False),
        PROP: allocate_district_quota(projects, budget, rollover=True),
    }
    comp_rows, dist_rows = {}, {}
    for key, fset in rule_sets.items():
        m, d = summarize_rule(projects, budget, matrix, fset)
        comp_rows[key] = m
        dist_rows[key] = d
    comparison = pd.DataFrame.from_dict(comp_rows, orient="index")
    distribution = pd.DataFrame.from_dict(dist_rows, orient="index")
    funded_df = pd.DataFrame(
        {"project_id": projects["project_id"]}
        | {key: projects["project_id"].isin(fset).astype(int) for key, fset in rule_sets.items()}
    )
    return projects, ballots, matrix, budget, comparison, distribution, funded_df, district_pop


@st.cache_data(show_spinner=False)
def live_results(budget: float) -> pd.DataFrame:
    """Compare Current rule vs. District-first (+ leftovers) at any city budget."""
    live_sets = {
        CUR: run_greedy(p, budget),
        PROP: allocate_district_quota(p, budget, rollover=True),
    }
    rows = []
    for key, fset in live_sets.items():
        m, _ = summarize_rule(p, budget, X, fset)
        rows.append(
            {
                "Rule": NAMES[key],
                "Projects built": m["Projects"],
                "Voters reached": m["At least 1 pick"],
                "Districts funded": m["Districts"],
            }
        )
    return pd.DataFrame(rows)


p, b, X, B, comp, dist, funded, dpop = load()
cost_lookup = dict(zip(p.project_id, p.cost))
g = comp.loc[CUR]
prop_row = comp.loc[PROP]


def pricier_wins_rate(df: pd.DataFrame) -> float:
    """Share of project pairs where the pricier project receives more votes (50% = no link)."""
    c_vals = df["cost"].to_numpy()
    a_vals = df["approvals"].to_numpy()
    dc = c_vals[:, None] - c_vals[None, :]
    da = a_vals[:, None] - a_vals[None, :]
    mask = (dc > 0) & (da != 0)
    return float((da[mask] > 0).mean()) if mask.any() else 0.5


@st.cache_resource(show_spinner=False)
def ch1_cached():
    cat = (
        p.assign(theme=p.category_en.map(lambda s: SHORT_THEMES.get(s, s)))
        .groupby("theme")
        .size()
        .rename("Projects")
        .reset_index()
        .sort_values("Projects")
    )
    fig_cat = (
        px.bar(
            cat,
            x="Projects",
            y="theme",
            orientation="h",
            labels={"theme": "", "Projects": "Projects"},
            title="Projects by category",
            color_discrete_sequence=[OCHRE],
            height=360,
        )
        .update_yaxes(automargin=True)
        .update_traces(hovertemplate="%{y}<br><b>%{x} projects</b><extra></extra>")
    )
    fig_cost = (
        px.histogram(
            p,
            x="cost",
            nbins=24,
            title="What projects cost",
            labels={"cost": "Project cost (€)"},
            color_discrete_sequence=[TERRACOTTA],
            height=360,
        )
        .update_xaxes(tickprefix="€")
        .update_yaxes(title="Projects")
        .update_traces(hovertemplate="Cost range: €%{x}<br><b>%{y} projects</b><extra></extra>")
    )
    table_df = (
        p[["name_en", "category_en", "district", "cost", "approvals"]]
        .rename(
            columns={
                "name_en": "Project",
                "category_en": "Category",
                "district": "District",
                "cost": "Cost",
                "approvals": "Votes",
            }
        )
        .sort_values("Votes", ascending=False)
    )
    return fig_cat, fig_cost, table_df


@st.cache_resource(show_spinner=False)
def ch2_static():
    rho = float(stats.spearmanr(p.cost, p.approvals)[0])
    city_higher = pricier_wins_rate(p)
    p_themes = p.assign(theme_short=p.category_en.map(lambda s: SHORT_THEMES.get(s, s)))
    district_options = ["All 20 districts"] + [
        f"{int(r.district_number)}. {r.district_name.split('/')[0].strip()}"
        for r in dpop.sort_values("district_number").itertuples()
    ]
    district_id_map = {
        f"{int(r.district_number)}. {r.district_name.split('/')[0].strip()}": int(r.district_number)
        for r in dpop.itertuples()
    }

    edges = [0, 10_000, 50_000, 150_000, 249_999, 250_000]
    labels = ["Up to €10k", "€10–50k", "€50–150k", "€150–250k", "€250k cap"]
    q = p.assign(
        band=pd.cut(p.cost, edges, labels=labels, include_lowest=True),
        per1k=p.approvals / (p.cost / 1000),
    )
    bands = q.groupby("band", observed=True).agg(avg=("approvals", "mean"), per1k=("per1k", "median"))
    fig_avg = (
        px.bar(
            bands.reset_index(),
            x="band",
            y="avg",
            text_auto=".0f",
            labels={"band": "Price tier", "avg": "Average votes"},
            title="Average votes per project",
            color_discrete_sequence=[OCHRE],
            height=360,
        )
        .update_traces(hovertemplate="%{x}<br><b>%{y:.0f} average votes</b><extra></extra>")
    )
    fig_val = (
        px.bar(
            bands.reset_index(),
            x="band",
            y="per1k",
            text_auto=".1f",
            log_y=True,
            labels={"band": "Price tier", "per1k": "Votes per €1,000"},
            title="Votes earned per €1,000 spent",
            color_discrete_sequence=[FOREST],
            height=360,
        )
        .update_yaxes(tickvals=[0.5, 1, 2, 5, 10, 20])
        .update_traces(hovertemplate="%{x}<br><b>%{y:.1f} votes per €1,000</b><extra></extra>")
    )

    q["log_a"], q["log_c"] = np.log(q.approvals), np.log(q.cost)
    fits = {
        "Price": smf.ols("log_a ~ log_c", q).fit(),
        "Category": smf.ols("log_a ~ C(category_en)", q).fit(),
        "District": smf.ols("log_a ~ C(district_number)", q).fit(),
        "All three": smf.ols("log_a ~ log_c + C(category_en) + C(district_number)", q).fit(),
    }
    r2 = {k: float(m.rsquared) for k, m in fits.items()}
    bfull = float(fits["All three"].params["log_c"])
    r2df = pd.DataFrame(
        {
            "Factor": list(r2.keys()),
            "Share explained": list(r2.values()),
            "Label": [f"{v * 100:.0f}%" for v in r2.values()],
        }
    )
    fig_r2 = (
        px.bar(
            r2df,
            x="Share explained",
            y="Factor",
            orientation="h",
            text="Label",
            color="Factor",
            color_discrete_map={
                "Price": OCHRE,
                "Category": SLATE,
                "District": TERRACOTTA,
                "All three": PLUM,
            },
            title="Share of vote differences explained",
            labels={"Factor": "", "Share explained": "Share explained"},
            height=320,
        )
        .update_layout(showlegend=False)
        .update_xaxes(tickformat=".0%", range=[0, 0.4])
        .update_traces(hovertemplate="%{y}<br><b>%{x:.1%} explained</b><extra></extra>")
    )

    d_votes = (
        p.groupby(["district_number", "district"])
        .agg(projects=("project_id", "count"), votes=("approvals", "sum"))
        .reset_index()
        .merge(dpop, on="district_number", how="left")
    )
    total_votes = int(d_votes["votes"].sum())
    d_votes["vote_share"] = d_votes["votes"] / total_votes
    d_votes["ratio"] = d_votes["vote_share"] / d_votes["population_share"]
    d_votes["short_label"] = (
        d_votes["district_number"].astype(str)
        + ". "
        + d_votes["district_name"].str.split("/").str[0].str.strip()
    )
    d_votes["standing"] = np.where(
        d_votes["ratio"] >= 1.0, "Above population share", "Below population share"
    )
    d_corr = float(stats.pearsonr(d_votes["population_share"], d_votes["votes"])[0])
    top_d = d_votes.loc[d_votes["ratio"].idxmax()]
    bot_d = d_votes.loc[d_votes["ratio"].idxmin()]

    highlight_ids = {1, 3, 4, 6, 8, 17}
    d_plot = d_votes.assign(
        label=np.where(d_votes["district_number"].isin(highlight_ids), d_votes["short_label"], "")
    )
    fig_dp = px.scatter(
        d_plot,
        x="population_share",
        y="votes",
        color="standing",
        symbol="standing",
        text="label",
        hover_name="district_name",
        custom_data=["population_share", "vote_share", "ratio", "projects", "population_est_2024"],
        color_discrete_map={"Above population share": FOREST, "Below population share": TERRACOTTA},
        symbol_map={"Above population share": "circle", "Below population share": "diamond"},
        labels={"population_share": "Share of population", "votes": "Votes", "standing": ""},
        title="District population vs. votes",
        height=440,
    )
    max_share = float(d_votes["population_share"].max()) * 1.18
    fig_dp.add_trace(
        go.Scatter(
            x=[0, max_share],
            y=[0, max_share * total_votes],
            mode="lines",
            name="Equal share (1.0×)",
            line=dict(color=LINE, dash="dash", width=1.5),
            hoverinfo="skip",
        )
    )
    fig_dp.update_layout(margin=dict(t=96, l=8, r=24, b=36))
    fig_dp.update_traces(
        selector=dict(mode="markers+text"),
        marker=dict(size=10, opacity=0.9),
        textposition="top left",
        textfont=dict(size=11, color=TEXT),
        cliponaxis=False,
        hovertemplate=(
            "<b>%{hovertext}</b><br>"
            "Pop. share: %{customdata[0]:.1%} (~%{customdata[4]:,} residents)<br>"
            "Votes: %{y:,} (%{customdata[1]:.1%} of all votes)<br>"
            "Vote-to-pop ratio: <b>%{customdata[2]:.2f}×</b> | Projects: %{customdata[3]}<extra></extra>"
        ),
    )
    fig_dp.update_xaxes(tickformat=".0%", range=[0.015, max_share])
    fig_dp.update_yaxes(range=[0, int(d_votes["votes"].max() * 1.18)])

    ranked = d_votes.sort_values("ratio", ascending=True).copy()
    ranked["ratio_label"] = ranked["ratio"].map(lambda v: f"{v:.2f}×")
    fig_rank = (
        px.bar(
            ranked,
            x="ratio",
            y="short_label",
            orientation="h",
            text="ratio_label",
            color="standing",
            custom_data=["population_share", "vote_share", "votes"],
            color_discrete_map={"Above population share": FOREST, "Below population share": TERRACOTTA},
            labels={"short_label": "", "ratio": "Vote / pop ratio", "standing": ""},
            title="Vote share vs. population (1.0× = equal)",
            height=600,
        )
        .add_vline(x=1.0, line_dash="dash", line_color=LINE, line_width=1.5)
        .update_layout(margin=dict(t=88, l=8, r=28, b=36))
        .update_yaxes(automargin=True, dtick=1, tickfont=dict(size=11))
        .update_xaxes(ticksuffix="×", range=[0, 2.05])
        .update_traces(
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=11),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Vote-to-pop ratio: <b>%{x:.2f}×</b><br>"
                "Pop. share: %{customdata[0]:.1%} | Vote share: %{customdata[1]:.1%} (%{customdata[2]:,} votes)<extra></extra>"
            ),
        )
    )

    tbl = (
        d_votes.sort_values("ratio", ascending=False)[
            ["short_label", "population_share", "population_est_2024", "votes", "vote_share", "ratio"]
        ]
        .assign(
            population_share=lambda df: df["population_share"] * 100,
            vote_share=lambda df: df["vote_share"] * 100,
        )
        .rename(
            columns={
                "short_label": "District",
                "population_share": "Pop. share",
                "population_est_2024": "Est. 2024 pop.",
                "votes": "Votes",
                "vote_share": "Vote share",
                "ratio": "Vote / pop",
            }
        )
    )

    n_big_150 = b.project_ids.map(lambda ids: sum(cost_lookup[i] > 150_000 for i in ids))
    more_150 = float(n_big_150.mean() / (3 * int((p.cost > 150_000).sum()) / len(p)) - 1)

    return {
        "rho": rho,
        "city_higher": city_higher,
        "p_themes": p_themes,
        "district_options": district_options,
        "district_id_map": district_id_map,
        "bands": bands,
        "fig_avg": fig_avg,
        "fig_val": fig_val,
        "r2": r2,
        "bfull": bfull,
        "fig_r2": fig_r2,
        "d_corr": d_corr,
        "top_d": top_d,
        "bot_d": bot_d,
        "fig_dp": fig_dp,
        "fig_rank": fig_rank,
        "tbl": tbl,
        "more_150": more_150,
    }


@st.cache_resource(show_spinner=False)
def ch2_scatter_cached(chosen_district: str):
    c2 = ch2_static()
    p_themes = c2["p_themes"]
    if chosen_district == "All 20 districts":
        sub = p_themes
        title_txt = "Cost vs. votes (183 projects)"
    else:
        did = c2["district_id_map"][chosen_district]
        sub = p_themes[p_themes.district_number == did]
        title_txt = f"Cost vs. votes: {chosen_district}"
    sub_rho = float(stats.spearmanr(sub.cost, sub.approvals)[0])
    sub_pct = pricier_wins_rate(sub)
    top_proj = sub.loc[sub.approvals.idxmax()]
    fig_scatter = px.scatter(
        sub,
        x="cost",
        y="approvals",
        color="theme_short",
        log_x=True,
        color_discrete_sequence=THEME_COLORS,
        hover_name="name_en",
        custom_data=["district", "category_en"],
        title=title_txt,
        labels={"cost": "Cost (€)", "approvals": "Votes", "theme_short": ""},
        height=490,
    )
    fig_scatter.update_layout(
        margin=dict(t=136, l=8, r=14, b=36),
        title=dict(y=0.98, yanchor="top"),
        legend=dict(orientation="h", y=1.03, yanchor="bottom", x=0, xanchor="left", font=dict(size=12)),
    )
    fig_scatter.update_traces(
        marker=dict(size=9 if len(sub) > 25 else 12, opacity=0.88),
        hovertemplate=(
            "<b>%{hovertext}</b><br>"
            "%{customdata[1]}<br>"
            "%{customdata[0]}<br>"
            "Cost: €%{x:,.0f} | Votes: %{y:,}<extra></extra>"
        ),
    )
    return money_axis(fig_scatter), len(sub), sub_rho, sub_pct, top_proj.name_en, int(top_proj.approvals), float(top_proj.cost)


@st.cache_resource(show_spinner=False)
def ch2_ballot_tier_cached(tier: str):
    thresholds = {
        "€50k+": ("projects over €50k", lambda c: c > 50_000),
        "€100k+": ("projects over €100k", lambda c: c > 100_000),
        "€150k+": ("projects over €150k", lambda c: c > 150_000),
        "€250k": ("projects at the €250k cap", lambda c: c >= 250_000),
    }
    tier_desc, pred = thresholds[tier]
    n_tier = b.project_ids.map(lambda ids: sum(pred(cost_lookup[i]) for i in ids))
    k_tier = int(p.cost.map(pred).sum())
    obs = n_tier.value_counts(normalize=True).reindex(range(4), fill_value=0)
    exp = pd.Series(stats.hypergeom(len(p), k_tier, 3).pmf(range(4)), index=range(4))
    x_label = f"{tier} picks on a ballot"
    ballot_df = (
        pd.DataFrame({"Real ballots": obs, "Random picks": exp})
        .rename_axis(x_label)
        .reset_index()
        .melt(x_label, var_name="Source", value_name="Share of ballots")
    )
    fig_big = (
        px.bar(
            ballot_df,
            x=x_label,
            y="Share of ballots",
            color="Source",
            barmode="group",
            text_auto=".0%",
            color_discrete_map={"Real ballots": FOREST, "Random picks": NOT_BUILT},
            labels={"Source": ""},
            title=f"{tier} projects per 3-pick ballot",
            height=380,
        )
        .update_yaxes(tickformat=".0%", range=[0, float(ballot_df["Share of ballots"].max()) * 1.2])
        .update_xaxes(dtick=1)
        .update_traces(
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{fullData.name}<br>%{x} projects: <b>%{y:.1%}</b><extra></extra>",
        )
    )
    more_tier = float(n_tier.mean() / (3 * k_tier / len(p)) - 1)
    any_tier = float((n_tier >= 1).mean())
    return fig_big, tier_desc, k_tier, more_tier, any_tier


@st.cache_resource(show_spinner=False)
def ch3_static():
    d0 = dist.loc[CUR]
    ordered_p = p.assign(_pid=p["project_id"].astype(int)).sort_values(
        ["votes", "cost", "_pid"], ascending=[False, True, True]
    )
    greedy_order, _spent = [], 0.0
    for _r in ordered_p.itertuples():
        if _spent + _r.cost <= B:
            greedy_order.append(_r.project_id)
            _spent += _r.cost
    greedy_seq = p.set_index("project_id").loc[greedy_order].reset_index()
    p_view = p.assign(
        Status=p.project_id.isin(greedy_order).map({True: "Funded", False: "Not funded"})
    )
    big = p_view[(p_view.Status == "Funded") & (p_view.cost >= 200_000)]
    dropped = p_view[p_view.Status == "Not funded"]
    dropped_cheap = dropped[dropped.cost <= 50_000]

    by_d = (
        p_view.groupby("district_number")
        .agg(
            proposed=("project_id", "count"),
            built=("Status", lambda s: int((s == "Funded").sum())),
            spent=("cost", lambda s: float(s[p_view.loc[s.index, "Status"] == "Funded"].sum())),
        )
        .reset_index()
        .merge(dpop[["district_number", "district_name", "population_est_2024"]], on="district_number")
    )
    by_d["clean_name"] = (
        by_d["district_name"].str.split("/").str[0].str.strip().str.replace(" -", "-", regex=False)
    )
    by_d["short"] = by_d["district_number"].astype(str) + ". " + by_d["clean_name"]
    zero_districts = by_d[by_d["built"] == 0].sort_values("district_number")
    zero_names = " and ".join(f"**{r.clean_name}**" for r in zero_districts.itertuples())
    zero_names_plain = " and ".join(
        f"District {int(r.district_number)} ({r.clean_name})" for r in zero_districts.itertuples()
    )
    zero_pop = int(zero_districts["population_est_2024"].sum())
    top_funded_d = by_d.loc[by_d["spent"].idxmax()]

    fig_status = px.scatter(
        p_view,
        x="cost",
        y="approvals",
        color="Status",
        symbol="Status",
        log_x=True,
        hover_name="name_en",
        custom_data=["district", "Status"],
        labels={"cost": "Cost (€)", "approvals": "Votes", "Status": ""},
        color_discrete_map={"Funded": FOREST, "Not funded": NOT_BUILT},
        symbol_map={"Funded": "circle", "Not funded": "x-thin-open"},
        title="Funded vs. dropped projects",
        height=390,
    )
    fig_status.update_traces(
        marker=dict(size=9, line=dict(width=1.5)),
        hovertemplate=(
            "<b>%{hovertext}</b><br>"
            "%{customdata[0]}<br>"
            "Status: <b>%{customdata[1]}</b><br>"
            "Cost: €%{x:,.0f} | Votes: %{y:,}<extra></extra>"
        ),
    )
    fig_status = money_axis(fig_status)

    d_chart = by_d.sort_values("spent", ascending=True).copy()
    d_chart["Tier"] = np.where(
        d_chart["spent"] == 0,
        "€0",
        np.where(d_chart["spent"] >= 400_000, "€400k+", "Under €400k"),
    )
    d_chart["Spend label"] = d_chart["spent"].map(lambda v: "€0" if v == 0 else eur(v))
    fig_dist_spend = (
        px.bar(
            d_chart,
            x="spent",
            y="short",
            orientation="h",
            text="Spend label",
            color="Tier",
            custom_data=["built", "proposed", "population_est_2024"],
            color_discrete_map={"€400k+": FOREST, "Under €400k": OCHRE, "€0": TERRACOTTA},
            labels={"short": "", "spent": "Funded (€)", "Tier": ""},
            title="Budget funded per district",
            height=640,
        )
        .add_vline(x=400_000, line_dash="dash", line_color=MUTED, line_width=2)
        .add_annotation(
            x=415_000,
            y=0.04,
            yref="paper",
            yanchor="bottom",
            xanchor="left",
            text="€400k equal share",
            showarrow=False,
            font=dict(size=11, color=MUTED),
            bgcolor=CARD,
            borderpad=3,
        )
        .update_layout(
            margin=dict(t=106, l=8, r=28, b=36),
            title=dict(y=0.985, yanchor="top"),
            legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0, xanchor="left", font=dict(size=12)),
        )
        .update_yaxes(automargin=True, dtick=1, tickfont=dict(size=11))
        .update_xaxes(tickprefix="€", range=[0, float(d_chart["spent"].max()) * 1.32])
        .update_traces(
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=11),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Funded: <b>€%{x:,.0f}</b> (%{customdata[0]} of %{customdata[1]} projects)<br>"
                "Est. 2024 population: %{customdata[2]:,}<extra></extra>"
            ),
        )
    )

    picks_df = pd.DataFrame(
        {
            "Picks funded": [0, 1, 2, 3],
            "Voters": [int(d0[k]) for k in [0, 1, 2, 3]],
            "Share of voters": [d0[k] / len(b) for k in [0, 1, 2, 3]],
        }
    )
    picks_df["Bar label"] = [
        f"{s:.0%} ({v:,})" for s, v in zip(picks_df["Share of voters"], picks_df["Voters"])
    ]
    fig_picks = (
        px.bar(
            picks_df,
            x="Picks funded",
            y="Share of voters",
            text="Bar label",
            custom_data=["Voters"],
            title="How many picks each voter gets",
            color_discrete_sequence=[TERRACOTTA],
            height=360,
        )
        .update_yaxes(tickformat=".0%", range=[0, float(picks_df["Share of voters"].max()) * 1.18])
        .update_xaxes(dtick=1)
        .update_traces(
            textposition="outside",
            hovertemplate="%{x} picks funded<br><b>%{y:.1%} (%{customdata[0]:,} voters)</b><extra></extra>",
        )
    )
    picks_alt = (
        "Bar chart of funded picks per voter under the current rule: "
        + ", ".join(
            f"{r['Share of voters']:.0%} ({r['Voters']:,}) get {r['Picks funded']}"
            for _, r in picks_df.iterrows()
        )
        + "."
    )
    return {
        "d0": d0,
        "greedy_seq": greedy_seq,
        "big": big,
        "dropped": dropped,
        "dropped_cheap": dropped_cheap,
        "zero_districts": zero_districts,
        "zero_names": zero_names,
        "zero_names_plain": zero_names_plain,
        "zero_pop": zero_pop,
        "top_funded_d": top_funded_d,
        "fig_status": fig_status,
        "fig_dist_spend": fig_dist_spend,
        "fig_picks": fig_picks,
        "picks_alt": picks_alt,
        "sorted_ids": p.sort_values("name_en").project_id.tolist(),
        "id_to_name": dict(zip(p.project_id, p.name_en)),
    }


@st.cache_resource(show_spinner=False)
def ch3_drain_cached(k: int):
    greedy_seq = ch3_static()["greedy_seq"]
    sub = greedy_seq.iloc[:k]
    big_spent = float(sub.loc[sub.cost >= 200_000, "cost"].sum())
    small_spent = float(sub.loc[sub.cost < 200_000, "cost"].sum())
    rem = max(0.0, B - big_spent - small_spent)
    n_big_sub = int((sub.cost >= 200_000).sum())
    n_small_sub = k - n_big_sub
    bar_df = pd.DataFrame(
        {
            "Group": ["€200k+ projects", "Projects under €200k", "Budget left"],
            "Amount (€M)": [big_spent / 1e6, small_spent / 1e6, rem / 1e6],
            "Label": [
                f"{eur(big_spent)} ({big_spent / B:.0%})" if big_spent > 0 else "",
                f"{eur(small_spent)} ({small_spent / B:.0%})" if small_spent > 0 else "",
                f"{eur(rem)} left" if rem > 0 else "",
            ],
            "Row": ["€8M budget"] * 3,
        }
    )
    fig_drain = (
        px.bar(
            bar_df,
            x="Amount (€M)",
            y="Row",
            color="Group",
            orientation="h",
            text="Label",
            color_discrete_map={
                "€200k+ projects": TERRACOTTA,
                "Projects under €200k": FOREST,
                "Budget left": GRID,
            },
            labels={"Group": ""},
            title=f"€8M split ({k} funded)",
            height=215,
        )
        .update_layout(barmode="stack", margin=dict(t=88, l=8, r=14, b=28))
        .update_xaxes(range=[0, 8.05], tickprefix="€", ticksuffix="M", title="")
        .update_yaxes(showticklabels=False, title="")
        .update_traces(
            textposition="inside",
            insidetextanchor="middle",
            hovertemplate="%{fullData.name}: <b>€%{x:.2f}M</b><extra></extra>",
        )
    )
    return fig_drain, big_spent, small_spent, rem, n_big_sub, n_small_sub


@st.cache_resource(show_spinner=False)
def ch4_static():
    df_shift = p[["project_id", "district_number", "cost"]].merge(funded, on="project_id")
    for k_col in [CUR, STRICT, PROP]:
        df_shift[f"{k_col}_eur"] = np.where(df_shift[k_col] == 1, df_shift["cost"], 0.0)
    dist_shift = (
        df_shift.groupby("district_number", as_index=False)[[f"{CUR}_eur", f"{STRICT}_eur", f"{PROP}_eur"]]
        .sum()
        .merge(dpop[["district_number", "district_name", "population_est_2024"]], on="district_number")
    )
    dist_shift["clean_name"] = (
        dist_shift["district_name"].str.split("/").str[0].str.strip().str.replace(" -", "-", regex=False)
    )
    dist_shift["short"] = dist_shift["district_number"].astype(str) + ". " + dist_shift["clean_name"]
    dist_shift["delta_prop"] = dist_shift[f"{PROP}_eur"] - dist_shift[f"{CUR}_eur"]
    dist_shift["delta_strict"] = dist_shift[f"{STRICT}_eur"] - dist_shift[f"{CUR}_eur"]

    comp_rows_v = []
    for key in [CUR, PROP]:
        for k_picks in [0, 1, 2, 3]:
            v_cnt = int(dist.loc[key, k_picks])
            share = v_cnt / len(b)
            comp_rows_v.append(
                {
                    "Rule": NAMES[key],
                    "Picks funded": k_picks,
                    "Share of voters": share,
                    "Voters": v_cnt,
                    "Label": f"{share:.0%}<br>({v_cnt:,})",
                }
            )
    fig_h2h = (
        px.bar(
            pd.DataFrame(comp_rows_v),
            x="Picks funded",
            y="Share of voters",
            color="Rule",
            barmode="group",
            text="Label",
            custom_data=["Voters"],
            color_discrete_map=RULE_COLORS,
            title="Current rule vs. €400k per district",
            height=400,
        )
        .update_yaxes(tickformat=".0%", range=[0, 0.56])
        .update_xaxes(dtick=1)
        .update_traces(
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{fullData.name}<br>%{x} picks: <b>%{y:.1%} (%{customdata[0]:,} voters)</b><extra></extra>",
        )
    )

    cpv_df = pd.DataFrame(
        {
            "Rule": ["Current rule", "€400k / district"],
            "Cost per vote (€)": [g["Cost per vote"], prop_row["Cost per vote"]],
            "Label": [eur(g["Cost per vote"]), eur(prop_row["Cost per vote"])],
        }
    )
    fig_cpv = (
        px.bar(
            cpv_df,
            x="Cost per vote (€)",
            y="Rule",
            orientation="h",
            text="Label",
            color="Rule",
            color_discrete_map={"Current rule": TERRACOTTA, "€400k / district": FOREST},
            labels={"Rule": "", "Cost per vote (€)": "€ per vote"},
            title="Cost per vote (lower is better)",
            height=225,
        )
        .update_layout(showlegend=False, margin=dict(t=56, l=8, r=28, b=28))
        .update_yaxes(automargin=True)
        .update_xaxes(tickprefix="€", range=[0, float(cpv_df["Cost per vote (€)"].max()) * 1.34])
        .update_traces(
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br><b>€%{x:,.0f} per vote</b><extra></extra>",
        )
    )

    short_names = {CUR: "Current rule", STRICT: "Strict €400k", PROP: "€400k + leftovers"}
    show = comp.copy()
    show.index = [short_names[k] for k in show.index]
    show.index.name = "Rule"
    show = show[
        ["Projects", "Districts", "At least 1 pick", "All 3 picks", "Zero voters", "Cost per vote"]
    ].copy()
    for pct_col in ["At least 1 pick", "All 3 picks"]:
        show[pct_col] = show[pct_col] * 100
    show = show.rename(
        columns={
            "At least 1 pick": "≥1 pick",
            "All 3 picks": "All 3",
            "Zero voters": "0 picks",
            "Cost per vote": "Cost / vote",
        }
    )
    return dist_shift, fig_h2h, fig_cpv, show


@st.cache_resource(show_spinner=False)
def ch4_shift_cached(mode: str):
    dist_shift = ch4_static()[0]
    col_delta = "delta_prop" if mode.startswith("€400k +") else "delta_strict"
    col_new = f"{PROP}_eur" if mode.startswith("€400k +") else f"{STRICT}_eur"
    s_df = dist_shift.sort_values(col_delta, ascending=True).copy()
    s_df["Direction"] = np.where(s_df[col_delta] >= 0, "Gains budget", "Gives ground")
    s_df["Delta label"] = s_df[col_delta].map(
        lambda v: f"+{eur(v)}" if v > 0 else eur(v) if v < 0 else "€0"
    )
    max_abs = float(s_df[col_delta].abs().max()) * 1.75
    return (
        px.bar(
            s_df,
            x=col_delta,
            y="short",
            orientation="h",
            text="Delta label",
            color="Direction",
            custom_data=[f"{CUR}_eur", col_new],
            color_discrete_map={"Gains budget": FOREST, "Gives ground": TERRACOTTA},
            labels={"short": "", col_delta: "Change vs. today (€)", "Direction": ""},
            title="Budget change per district",
            height=620,
        )
        .add_vline(x=0, line_color=TEXT, line_width=1.5)
        .update_layout(margin=dict(t=86, l=8, r=24, b=32))
        .update_yaxes(automargin=True, dtick=1, tickfont=dict(size=11))
        .update_xaxes(tickprefix="€", range=[-max_abs, max_abs])
        .update_traces(
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=10),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Current rule: €%{customdata[0]:,.0f}<br>"
                "With €400k rule: €%{customdata[1]:,.0f}<br>"
                "Change: <b>€%{x:+,.0f}</b><extra></extra>"
            ),
        )
    )


@st.cache_resource(show_spinner=False)
def ch4_sim_cached(budget_m: float):
    per_d_k = (budget_m * 1000) / 20
    df_live = live_results(budget_m * 1e6).assign(
        ShortRule=lambda d: d["Rule"].map({NAMES[CUR]: "Current rule", NAMES[PROP]: "€400k / district"})
    )
    short_colors = {"Current rule": TERRACOTTA, "€400k / district": FOREST}
    fig_proj = (
        px.bar(
            df_live,
            x="Projects built",
            y="ShortRule",
            orientation="h",
            text_auto=True,
            labels={"ShortRule": "", "Projects built": "Projects"},
            color="ShortRule",
            color_discrete_map=short_colors,
            title=f"Projects (€{per_d_k:.0f}k/district)",
            height=240,
        )
        .update_layout(showlegend=False, margin=dict(t=48, l=8, r=24, b=16))
        .update_yaxes(automargin=True)
        .update_xaxes(range=[0, float(df_live["Projects built"].max()) * 1.22])
        .update_traces(
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br><b>%{x} projects built</b><extra></extra>",
        )
    )
    fig_reach = (
        px.bar(
            df_live,
            x="Voters reached",
            y="ShortRule",
            orientation="h",
            text_auto=".1%",
            labels={"ShortRule": "", "Voters reached": "Share reached"},
            color="ShortRule",
            color_discrete_map=short_colors,
            title="Voters reached (≥1 pick)",
            height=240,
        )
        .update_layout(showlegend=False, margin=dict(t=56, l=8, r=28, b=24))
        .update_xaxes(tickformat=".0%", range=[0, 1.24])
        .update_yaxes(automargin=True)
        .update_traces(
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br><b>%{x:.1%} of voters reached</b><extra></extra>",
        )
    )
    return fig_proj, fig_reach

# ---------------- Navigation ----------------
CHAPTERS = [
    "Overview",
    "Cost and votes",
    "The current rule",
    "Our proposal",
]
CHAPTER_SUBTITLES = {
    "Overview": "How €8M was decided in 2024",
    "Cost and votes": "Whether higher price wins more votes",
    "The current rule": "Why the current rule isn’t fair",
    "Our proposal": "€400k per district, leftovers citywide",
}
MOBILE_NAV_TABS = [
    ("Overview", ":material/home:"),
    ("Cost & votes", ":material/bar_chart:"),
    ("Current rule", ":material/balance:"),
    ("Proposal", ":material/verified:"),
]

if "chapter" not in st.session_state or st.session_state.chapter not in CHAPTERS:
    st.session_state.chapter = CHAPTERS[0]


def go_to(index: int) -> None:
    st.session_state.chapter = CHAPTERS[index]
    st.session_state._scroll_to_top = True


with st.sidebar:
    st.title("Toulouse 2024")
    st.caption("Participatory budget")
    chapter = st.radio(
        "Chapter",
        CHAPTERS,
        key="chapter",
        label_visibility="collapsed",
    )
    prev_chapter = st.session_state.get("_last_chapter")
    st.session_state._last_chapter = chapter
    if prev_chapter is not None and prev_chapter != chapter:
        st.session_state._scroll_to_top = True
    idx = CHAPTERS.index(chapter)
    bricks_html = "".join(
        f'<span class="{"now" if j == idx else "done" if j < idx else "todo"}"></span>'
        for j in range(len(CHAPTERS))
    )
    st.html(f'<div class="bricks" aria-hidden="true">{bricks_html}</div>')
    st.caption(f"Step {idx + 1} of {len(CHAPTERS)}. {CHAPTER_SUBTITLES[chapter]}.")

    with st.expander("Key terms", icon=":material/menu_book:"):
        st.markdown(
            "**Participatory budget**  \nCity funds that residents vote on directly.\n\n"
            "**Greedy rule**  \nToulouse’s current method. It sorts by votes and funds down the list until €8M runs out."
        )
    st.caption("Source: Pabulib (France_Toulouse_2024.pb)")


def chapter_nav() -> None:
    """Clean bottom navigation bar with Back, Next, editorial footer, and mobile app tab bar."""
    st.space("medium")
    align = "center" if idx == 0 else "distribute"
    with st.container(horizontal=True, horizontal_alignment=align):
        if idx > 0:
            st.button(
                CHAPTERS[idx - 1],
                on_click=go_to,
                args=(idx - 1,),
                icon=":material/arrow_back:",
            )

        if idx < len(CHAPTERS) - 1:
            st.button(
                CHAPTERS[idx + 1],
                on_click=go_to,
                args=(idx + 1,),
                type="primary",
                icon=":material/arrow_forward:",
                icon_position="right",
            )
        else:
            st.button(
                "Start over",
                on_click=go_to,
                args=(0,),
                icon=":material/replay:",
            )
    st.html(
        f'<footer class="app-footer">'
        f'<div class="footer-row">'
        f'<div class="footer-brand">'
        f'<img class="footer-logo" src="data:image/png;base64,{MIAGE_LOGO_B64}" width="54" height="54" alt="Université Toulouse 1 Capitole MIAGE">'
        f'<div><p class="footer-program">Master MIAGE 2IS</p>'
        f'<p class="footer-org">Université Toulouse Capitole</p></div>'
        f"</div>"
        f'<div class="footer-meta">'
        f'<p class="footer-line"><strong>Team:</strong> Folorunso Opeyemi Adesanya, Ignacio Argüelles Muñoz de Burgos, Nguyen Hoang Nhan Le, Gloria Cera</p>'
        f'<p class="footer-line muted"><strong>Data:</strong> Pabulib (France_Toulouse_2024.pb), INSEE 2024, Toulouse Métropole Open Data</p>'
        f"</div></div></footer>"
    )
    with st.container(key="mobile_bottom_nav", horizontal=True):
        for i, (short_label, icon) in enumerate(MOBILE_NAV_TABS):
            st.button(
                short_label,
                icon=icon,
                key=f"mnav_{i}",
                type="primary" if i == idx else "secondary",
                on_click=go_to,
                args=(i,),
                width="stretch",
            )
    if st.session_state.pop("_scroll_to_top", False):
        st.session_state._scroll_nonce = st.session_state.get("_scroll_nonce", 0) + 1
        st.html(
            f"""<script>
            // scroll-top-{st.session_state._scroll_nonce}
            (function() {{
                function toTop() {{
                    var selectors = [
                        'section.stMain',
                        '[data-testid="stMain"]',
                        '[data-testid="stAppViewContainer"]',
                        '.main'
                    ];
                    selectors.forEach(function(sel) {{
                        var el = document.querySelector(sel);
                        if (el) {{
                            el.scrollTop = 0;
                            if (el.scrollTo) el.scrollTo({{ top: 0, left: 0, behavior: 'instant' }});
                        }}
                    }});
                    if (document.scrollingElement) document.scrollingElement.scrollTop = 0;
                    document.documentElement.scrollTop = 0;
                    document.body.scrollTop = 0;
                    window.scrollTo({{ top: 0, left: 0, behavior: 'instant' }});
                }}
                toTop();
                requestAnimationFrame(toTop);
                setTimeout(toTop, 60);
                setTimeout(toTop, 200);
                setTimeout(toTop, 400);
            }})();
            </script>""",
            unsafe_allow_javascript=True,
        )


# =============================================================================
# CHAPTER 1: OVERVIEW
# =============================================================================
if chapter == CHAPTERS[0]:
    chapter_hero(
        'Who wins Toulouse’s <span class="hero-accent">€8 million?</span>',
        "In 2024, Toulouse handed €8 million to its residents. Neighbors proposed 183 projects for "
        "trees, bike lanes, and calmer streets, and 7,260 people voted for their favorites. "
        "How the city counts those votes decides what gets built and who gets left out.",
        HERO_BLUSH,
        skyline=True,
    )

    c1, c2, c3 = st.columns([1, 1, 1.55])
    with c1, st.container(border=True, height="stretch"):
        st.markdown("### The vote\nEvery resident picks **3 projects** they want built.")
    with c2, st.container(border=True, height="stretch"):
        st.markdown(
            f"### The budget\n**{eur(B)}** for the whole city. "
            "Projects cost from €250 to €250k."
        )
    with c3, st.container(border=True, height="stretch"):
        st.markdown(
            "### The current rule\n"
            "Sort projects by votes and fund from the top until the money runs out. "
            "It ignores price. Researchers call this the **greedy rule**."
        )

    st.space("small")
    st.header("The 2024 vote at a glance")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Projects proposed", f"{len(p):,}", border=True, height="stretch")
    k2.metric("Voters", f"{len(b):,}", border=True, height="stretch")
    k3.metric(
        "Votes cast",
        f"{int(p.approvals.sum()):,}",
        help="Up to 3 picks per voter.",
        border=True,
        height="stretch",
    )
    k4.metric(
        "Total requested",
        eur(p.cost.sum()),
        help=f"About {p.cost.sum() / B:.1f}× the €8M budget.",
        border=True,
        height="stretch",
    )
    st.caption(
        f"Residents asked for {p.cost.sum() / B:.1f}× more than Toulouse could fund. "
        f"Under the current rule, {int(g.Projects)} of {len(p)} projects get built, and 2 of 20 districts get €0."
    )

    st.header("Two questions we tested")
    q1, q2 = st.columns(2)
    with q1, st.container(border=True, height="stretch"):
        st.markdown(
            "### Does price change how people vote?\n"
            "We compare votes across price tiers, account for category and district, "
            "and test real ballots against random picks."
        )
    with q2, st.container(border=True, height="stretch"):
        st.markdown(
            "### Does the greedy rule spend €8M fairly?\n"
            "We measure who wins, who misses out, and what happens when every district gets €400k first."
        )

    fig_cat, fig_cost, table_df = ch1_cached()
    st.header("183 ideas across the city")
    left, right = st.columns(2)
    left.plotly_chart(
        fig_cat,
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
        alt="Horizontal bar chart of the 183 proposed projects by category, led by urban nature and sustainable mobility.",
    )
    right.plotly_chart(
        fig_cost,
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
        alt="Histogram of project costs from €250 to €250,000, showing many small projects and a cluster at the €250k cap.",
    )

    with st.expander(f"See all {len(p)} projects", icon=":material/table_view:"):
        st.dataframe(
            table_df,
            hide_index=True,
            width="stretch",
            column_config={"Cost": st.column_config.NumberColumn(format="€%d")},
            alt="Sortable table of all 183 citizen projects with category, district, cost in euros, and vote count.",
        )

    chapter_nav()


# =============================================================================
# CHAPTER 2: COST AND VOTES (Q1)
# =============================================================================
elif chapter == CHAPTERS[1]:
    c2 = ch2_static()
    rho, city_higher = c2["rho"], c2["city_higher"]
    bands, r2, bfull = c2["bands"], c2["r2"], c2["bfull"]
    d_corr, top_d, bot_d = c2["d_corr"], c2["top_d"], c2["bot_d"]

    chapter_hero(
        "Does a higher price win more votes?",
        f"Very little. When comparing two projects, the pricier one gets more votes {city_higher:.0%} of the time "
        f"(50% is a coin flip; correlation {rho:.2f}). "
        "Even so, the most popular project in Toulouse, bike parking with 590 votes, costs €12k.",
        HERO_TERRA,
    )

    @st.fragment
    def cost_votes_explorer() -> None:
        chosen_district = st.selectbox(
            "Filter by district to test whether cost still tracks votes locally",
            options=c2["district_options"],
            index=0,
        )
        fig_scatter, n_sub, sub_rho, sub_pct, top_name, top_votes, top_cost = ch2_scatter_cached(
            chosen_district
        )
        st.plotly_chart(
            fig_scatter,
            width="stretch",
            theme=None,
            config=PLOT_CONFIG,
            alt=f"Scatter plot of project cost on a log scale against votes for {chosen_district}, colored by category.",
        )
        st.caption(
            f"Showing {n_sub} projects: the pricier project gets more votes **{sub_pct:.0%}** of the time "
            f"(50% = no link; rank correlation {sub_rho:.2f}). "
            f"Top project: “{top_name}” ({top_votes:,} votes, {eur(top_cost)}). "
            "Hover a dot for details, or click a category above to filter."
        )

    cost_votes_explorer()

    st.header("Smaller projects stretch every euro")
    left, right = st.columns(2)
    left.plotly_chart(
        c2["fig_avg"],
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
        alt="Bar chart showing €250k cap projects average more votes than smaller tiers.",
    )
    right.plotly_chart(
        c2["fig_val"],
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
        alt="Log-scale bar chart showing projects under €10k earn roughly 20 times more votes per €1,000 than €250k projects.",
    )
    low = bands.loc[["Up to €10k", "€10–50k"], "avg"].mean()
    st.caption(
        f"Projects at the €250k cap average {bands.loc['€250k cap', 'avg']:.0f} votes versus "
        f"{low:.0f} for projects under €50k ({bands.loc['€250k cap', 'avg'] / low:.1f}×). "
        f"Per euro spent, projects up to €10k earn about "
        f"{bands.loc['Up to €10k', 'per1k'] / bands.loc['€250k cap', 'per1k']:.0f}× more votes."
    )

    st.header("District predicts more than price, but it is not the cause")
    st.plotly_chart(
        c2["fig_r2"],
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
        alt="Horizontal bar chart comparing share of vote differences explained: price 6%, category 9%, district 24%, and all three combined 34%.",
    )

    st.info(
        f"District accounts for **{r2['District'] * 100:.0f}%** of vote differences, making it the strongest "
        "recorded predictor. Even so, this is correlation, not causation. District acts as a stand-in for "
        "neighborhood population, uneven voter turnout, and local campaigning. All three factors combined "
        f"account for **{r2['All three'] * 100:.0f}%**; the remaining **{(1 - r2['All three']) * 100:.0f}%** "
        "comes from the project idea itself and how well residents promoted it.",
        title="Correlation, not causation",
        icon=":material/info:",
    )
    st.caption(
        f"Doubling a project’s price goes with about {100 * (2 ** bfull - 1):.0f}% more votes "
        "among projects in the same category and district (positive in 16 of 20 districts)."
    )

    st.header("Does district size explain the vote gap?")
    p1, p2, p3 = st.columns(3)
    p1.metric(
        "Toulouse population (2024)",
        f"{TOULOUSE_POP_2024:,}",
        help="Official INSEE municipal legal population in force on Jan 1, 2024 (2021 census baseline).",
        border=True,
        height="stretch",
    )
    p2.metric(
        "Residents who voted",
        f"{len(b) / TOULOUSE_POP_2024:.1%}",
        help=f"{len(b):,} voters out of {TOULOUSE_POP_2024:,} Toulouse residents.",
        border=True,
        height="stretch",
    )
    p3.metric(
        "Top vs. bottom turnout gap",
        f"{top_d['ratio'] / bot_d['ratio']:.1f}×",
        help=(
            f"Votes relative to population in {top_d['short_label']} ({top_d['ratio']:.2f}×) "
            f"compared with {bot_d['short_label']} ({bot_d['ratio']:.2f}×)."
        ),
        border=True,
        height="stretch",
    )

    @st.fragment
    def district_pop_section() -> None:
        view = st.segmented_control(
            "District population comparison view",
            options=["Scatter", "All 20 ranked", "Table"],
            default="Scatter",
            required=True,
            label_visibility="collapsed",
        )
        if view == "Scatter":
            st.plotly_chart(
                c2["fig_dp"],
                width="stretch",
                theme=None,
                config=PLOT_CONFIG,
                alt="Scatter plot of each Toulouse district's population share against votes received, with a dashed proportional parity line showing central districts well above parity and Mirail far below.",
            )
        elif view == "All 20 ranked":
            st.plotly_chart(
                c2["fig_rank"],
                width="stretch",
                theme=None,
                config=PLOT_CONFIG,
                alt="Horizontal bar chart ranking all 20 Toulouse districts by vote share divided by population share, from Les Chalets at 1.56x down to Mirail at 0.32x.",
            )
        else:
            st.dataframe(
                c2["tbl"],
                hide_index=True,
                width="stretch",
                column_config={
                    "Pop. share": st.column_config.NumberColumn(format="%.1f%%"),
                    "Est. 2024 pop.": st.column_config.NumberColumn(format="%d"),
                    "Votes": st.column_config.NumberColumn(format="%d"),
                    "Vote share": st.column_config.NumberColumn(format="%.1f%%"),
                    "Vote / pop": st.column_config.NumberColumn(format="%.2f×"),
                },
                alt="Table of all 20 Toulouse districts comparing population share, estimated 2024 population, votes received, vote share, and vote-to-population ratio.",
            )

    district_pop_section()

    st.caption(
        f"Larger districts tend to draw more votes (population explains {d_corr**2:.0%} of the difference; r = {d_corr:.2f}), yet participation is uneven. "
        f"{top_d['short_label']} holds {top_d['population_share']:.1%} of Toulouse’s population and wins "
        f"{top_d['vote_share']:.1%} of all votes ({top_d['ratio']:.2f}×). "
        f"{bot_d['short_label']} holds {bot_d['population_share']:.1%} of residents and gets "
        f"{bot_d['vote_share']:.1%} of votes ({bot_d['ratio']:.2f}×). "
        "Sources: INSEE legal population in force in 2024 (504,078); district shares from Toulouse Métropole Open Data (INSEE Grands Quartiers census)."
    )

    st.header("Voters favor big projects")

    @st.fragment
    def big_project_tester() -> None:
        tier = st.segmented_control(
            "Test what counts as a big project",
            options=["€50k+", "€100k+", "€150k+", "€250k"],
            default="€150k+",
            required=True,
        )
        fig_big, tier_desc, k_tier, more_tier, any_tier = ch2_ballot_tier_cached(tier)
        st.plotly_chart(
            fig_big,
            width="stretch",
            theme=None,
            config=PLOT_CONFIG,
            alt=f"Grouped bar chart showing real ballots include {tier_desc} more frequently than random selection predicts.",
        )
        st.caption(
            f"Voters pick {tier_desc} {more_tier:+.0%} more often than chance ({k_tier} of {len(p)} projects). "
            f"{any_tier:.0%} of all ballots include at least one."
        )

    big_project_tester()

    more = c2["more_150"]
    st.success(
        f"Price has a small link to votes. Voters pick €150k+ projects **{more:.0%} more often** "
        f"than chance, and doubling price goes with **{100 * (2 ** bfull - 1):.0f}% more votes**. "
        f"Price accounts for **{r2['Price'] * 100:.0f}%** of vote differences, while district accounts for "
        f"**{r2['District'] * 100:.0f}%**, reflecting uneven "
        f"population and turnout rather than causation. Still, **{(1 - r2['All three']) * 100:.0f}%** of "
        "vote differences come from the projects themselves. Because the current rule ignores price, "
        "costly winners still take most of the €8M.",
        title="What the data shows",
        icon=":material/insights:",
    )

    chapter_nav()


# =============================================================================
# CHAPTER 3: THE CURRENT RULE (Q2 PART 1)
# =============================================================================
elif chapter == CHAPTERS[2]:
    c3 = ch3_static()
    d0 = c3["d0"]
    greedy_seq = c3["greedy_seq"]
    big, dropped, dropped_cheap = c3["big"], c3["dropped"], c3["dropped_cheap"]
    zero_districts = c3["zero_districts"]
    zero_names, zero_names_plain, zero_pop = c3["zero_names"], c3["zero_names_plain"], c3["zero_pop"]
    top_funded_d = c3["top_funded_d"]

    chapter_hero(
        "Why the current rule isn’t fair",
        "Toulouse funds the highest-approved projects first until €8M runs out. "
        "Follow the money in four steps to see who loses.",
        HERO_PLUM,
    )

    # ---- Step 1: Big projects drain the budget ----
    st.header("1. Big projects drain the €8M first")
    st.markdown(
        f"The rule ranks by total votes. Price never counts. "
        f"As a result, **{len(big)} costly projects** take **{big.cost.sum() / B:.0%}** of the entire budget."
    )

    @st.fragment
    def budget_drain_walk() -> None:
        stops = {
            "First 10 funded": 10,
            "First 25 funded": 25,
            "First 50 funded": 50,
            f"All {len(greedy_seq)} funded": len(greedy_seq),
        }
        stage = st.segmented_control(
            "Step through how the €8M gets spent",
            options=list(stops.keys()),
            default=f"All {len(greedy_seq)} funded",
            required=True,
        )
        k = stops[stage]
        fig_drain, big_spent, small_spent, rem, n_big_sub, n_small_sub = ch3_drain_cached(k)

        b1, b2, b3 = st.columns(3)
        b1.metric(
            "€200k+ projects",
            eur(big_spent),
            help=f"{n_big_sub} projects ({big_spent / B:.0%} of the €8M budget).",
            border=True,
            height="stretch",
        )
        b2.metric(
            "Projects under €200k",
            eur(small_spent),
            help=f"{n_small_sub} projects ({small_spent / B:.0%} of the €8M budget).",
            border=True,
            height="stretch",
        )
        b3.metric(
            "Budget left",
            eur(rem),
            help=f"{len(p) - k} projects still waiting.",
            border=True,
            height="stretch",
        )
        st.plotly_chart(
            fig_drain,
            width="stretch",
            theme=None,
            config=PLOT_CONFIG,
            alt=f"Stacked horizontal bar of the €8M budget after {k} funded projects: {eur(big_spent)} on €200k+ projects, {eur(small_spent)} on smaller projects, and {eur(rem)} remaining.",
        )

    budget_drain_walk()

    # ---- Step 2: Affordable ideas get squeezed out ----
    st.header(f"2. {len(dropped)} citizen projects get cut")
    st.markdown(
        f"Once the €8M is gone, **{len(dropped_cheap)} affordable projects** (€50k or less) are left unbuilt. "
        f"Together, dropped projects carry **{int(dropped.approvals.sum()):,} votes**."
    )
    st.plotly_chart(
        c3["fig_status"],
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
        alt="Scatter plot separating funded projects in green circles from dropped projects in warm grey crosses, showing dozens of affordable proposals left unfunded.",
    )
    st.caption(
        f"Half of the {len(dropped)} dropped projects cost {eur(dropped.cost.median())} or less."
    )

    # ---- Step 3: Entire districts get €0 ----
    st.header(f"3. {len(zero_districts)} entire districts get €0")
    st.markdown(
        "€8M divided equally among 20 districts is **€400k each**.  \n"
        f"Under the current rule, **{top_funded_d['clean_name']}** gets **{eur(top_funded_d['spent'])}** (more than double).  \n"
        f"{zero_names} get **€0**."
    )
    st.plotly_chart(
        c3["fig_dist_spend"],
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
        alt="Horizontal bar chart of €8M spending across all 20 districts under the current rule, ranging from €877k in Trois Cocus down to €0 in Lapujade and Mirail-Université.",
    )
    st.caption(
        f"Four districts get over €700k each. {zero_names_plain} ({zero_pop:,} residents total) get €0."
    )

    # ---- Step 4: Uneven outcomes for voters ----
    st.header(f"4. {int(d0[0]):,} voters get nothing. {int(d0[3]):,} get all three.")
    st.markdown("Every resident casts three votes. Outcomes are nowhere near equal.")
    v1, v2, v3 = st.columns(3)
    v1.metric(
        "Voters with 0 picks",
        f"{int(d0[0]):,}",
        help=f"{d0[0] / len(b):.1%} of all voters saw none of their 3 picks built.",
        border=True,
        height="stretch",
    )
    v2.metric(
        "Voters with all 3 picks",
        f"{int(d0[3]):,}",
        help=f"{d0[3] / len(b):.1%} of all voters saw all 3 picks built.",
        border=True,
        height="stretch",
    )
    v3.metric(
        "Districts with €0",
        f"{len(zero_districts)} of 20",
        help=f"{zero_names_plain} receive €0 under the current rule.",
        border=True,
        height="stretch",
    )
    st.plotly_chart(
        c3["fig_picks"],
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
        alt=c3["picks_alt"],
    )

    st.header("Check any project")
    pick = st.selectbox(
        "Search all 183 projects",
        c3["sorted_ids"],
        index=None,
        format_func=c3["id_to_name"].get,
        placeholder="Search by name, like “bike”, “tree”, or “park”…",
    )
    if pick is not None:
        pr = p.set_index("project_id").loc[pick]
        fr = funded.set_index("project_id").loc[pick]
        rank = int(p.approvals.rank(ascending=False, method="min")[p.project_id == pick].iloc[0])
        with st.container(border=True):
            st.markdown(f"### {pr.name_en}")
            st.caption(f"{pr.category_en}, District {pr.district}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Cost", eur(pr.cost))
            m2.metric("Votes", f"{int(pr.approvals):,}")
            m3.metric("Vote rank", f"#{rank}", help=f"Ranked #{rank} out of {len(p)} projects by votes.")
            if fr[CUR] == 1:
                st.badge("Funded under the current rule", icon=":material/check:", color="green")
            else:
                st.badge("Dropped under the current rule", icon=":material/close:", color="gray")

    st.success(
        f"The current rule spends every euro on **{int(g.Projects)} projects**, "
        f"drops **{len(dropped)} citizen proposals**, leaves **2 districts with €0**, "
        f"and leaves **{int(d0[0]):,} voters** with nothing. "
        "Next, see a fairer way to spend the same €8M.",
        title="The bottom line",
        icon=":material/balance:",
    )

    chapter_nav()


# =============================================================================
# CHAPTER 4: OUR PROPOSAL (€400k PER DISTRICT — TASK 3)
# =============================================================================
else:
    chapter_hero(
        "Give every district €400k first",
        "We divide €8M into €400k per district. "
        "Then we choose the projects with the highest approval in each district.",
        HERO_SAGE,
    )

    # ---- Section 1: Unique headline impact metrics ----
    st.header("The headline impact at €8M")
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Projects built",
        f"{int(prop_row.Projects)}",
        f"{int(prop_row.Projects - g.Projects):+d} vs. today",
        border=True,
        height="stretch",
    )
    c2.metric(
        "Districts funded",
        f"{int(prop_row.Districts)} of 20",
        f"{int(prop_row.Districts - g.Districts):+d} vs. today",
        border=True,
        height="stretch",
    )
    c3.metric(
        "Unspent budget",
        eur(prop_row["Unspent (€)"]),
        help="99.999% of Toulouse’s €8M budget goes into citizen projects.",
        border=True,
        height="stretch",
    )

    # ---- Section 2: Where the money shifts per district ----
    _, fig_h2h, fig_cpv, show = ch4_static()
    st.header("Where the money shifts")
    st.markdown(
        "Money shifts from the busiest districts to neighborhoods that got little or nothing.  \n"
        "**Mirail-Université** gains **+€403k**. **Lapujade** gains **+€383k**. **Croix-de-Pierre** gains **+€380k**."
    )

    @st.fragment
    def district_shift_chart() -> None:
        mode = st.segmented_control(
            "Choose which version of the €400k rule to view",
            options=["€400k + leftovers (proposal)", "Strict €400k cap only"],
            default="€400k + leftovers (proposal)",
            required=True,
            label_visibility="collapsed",
        )
        st.plotly_chart(
            ch4_shift_cached(mode),
            width="stretch",
            theme=None,
            config=PLOT_CONFIG,
            alt="Diverging horizontal bar chart showing budget gains in green for underserved districts like Mirail-Université and Lapujade, and reductions in terracotta for top-funded districts like Trois Cocus and Minimes.",
        )

    district_shift_chart()

    st.space("small")
    st.info(
        "After giving every district €400k first, we observed two clear improvements across Toulouse: "
        "higher voter coverage and lower cost per vote.",
        title="Our observations after applying €400k per district",
        icon=":material/insights:",
    )

    # ---- Section 3: Observation 1 — Voter coverage (unique metrics + h2) ----
    st.header("1. Voter coverage: more voters get what they picked")
    st.markdown(
        "Voter coverage is the share of residents who see at least one of their three choices built.  \n"
        "Because every district receives funding, voters in smaller neighborhoods no longer walk away empty-handed.  \n"
        f"Coverage rises from **{g['At least 1 pick']:.1%} to {prop_row['At least 1 pick']:.1%}**, "
        f"cutting left-out voters from **{int(g['Zero voters']):,} to {int(prop_row['Zero voters']):,}**."
    )
    vc1, vc2, vc3 = st.columns(3)
    vc1.metric(
        "Voters reached (≥1 pick)",
        f"{prop_row['At least 1 pick']:.1%}",
        pts(prop_row["At least 1 pick"] - g["At least 1 pick"]),
        border=True,
        height="stretch",
    )
    vc2.metric(
        "Left-out voters (0 picks)",
        f"{int(prop_row['Zero voters']):,}",
        f"{int(prop_row['Zero voters'] - g['Zero voters']):+d}",
        delta_color="inverse",
        help=f"Down from {g['No picks']:.1%} to {prop_row['No picks']:.1%} of all voters.",
        border=True,
        height="stretch",
    )
    vc3.metric(
        "Voters with all 3 picks",
        f"{int(prop_row['All 3 voters']):,}",
        f"{int(prop_row['All 3 voters'] - g['All 3 voters']):+d}",
        help=f"{prop_row['All 3 picks']:.0%} of all voters (up from {g['All 3 picks']:.0%}).",
        border=True,
        height="stretch",
    )
    st.plotly_chart(
        fig_h2h,
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
        alt="Grouped bar chart comparing funded picks per voter between Current rule and €400k per district, showing 0-pick voters drop from 400 to 83 and 3-pick voters climb from 2,608 to 3,118.",
    )

    # ---- Section 4: Observation 2 — Cost per vote (unique metrics + h2) ----
    st.header("2. Cost in euros per vote: every euro reaches more voters")
    saved_per_vote = g["Cost per vote"] - prop_row["Cost per vote"]
    extra_votes = int(prop_row["Approvals"] - g["Approvals"])
    st.markdown(
        "Cost per vote divides the €8M spent by the total votes on funded projects. Lower means each euro backs more resident choices.  \n"
        "Capping each district at €400k stops any single area from stacking multiple €250k projects, leaving room for more popular smaller ideas.  \n"
        f"Cost drops from **{eur(g['Cost per vote'])} to {eur(prop_row['Cost per vote'])} per vote** "
        f"(**€{saved_per_vote:.0f} less**), satisfying **+{extra_votes:,} more votes** with the same €8M."
    )
    ef1, ef2, ef3 = st.columns(3)
    ef1.metric(
        "Cost per vote",
        eur(prop_row["Cost per vote"]),
        f"{prop_row['Cost per vote'] - g['Cost per vote']:+,.0f} €",
        delta_color="inverse",
        help="Budget spent divided by total votes for funded projects. Lower is better.",
        border=True,
        height="stretch",
    )
    ef2.metric(
        "Total votes satisfied",
        f"{int(prop_row['Approvals']):,}",
        f"+{extra_votes:,} vs. today",
        border=True,
        height="stretch",
    )
    ef3.metric(
        "Evenness across voters",
        f"{prop_row['Evenness']:.0%}",
        pts(prop_row["Evenness"] - g["Evenness"]),
        help="How evenly funded picks are shared across voters. 100% means every voter gets the same count.",
        border=True,
        height="stretch",
    )
    st.plotly_chart(
        fig_cpv,
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
        alt="Horizontal bar chart comparing cost per satisfied vote: €537 under the current rule versus €486 under €400k per district.",
    )

    # ---- Section 3: Try another budget ----
    @st.fragment
    def budget_simulator() -> None:
        st.header("Try another city budget")
        budget_m = st.slider(
            "City budget",
            min_value=4.0,
            max_value=12.0,
            value=8.0,
            step=0.5,
            format="€%.1fM",
            help="Each district gets 1/20 of the budget first, with leftovers spent citywide.",
        )
        fig_proj, fig_reach = ch4_sim_cached(budget_m)
        left, right = st.columns(2)
        left.plotly_chart(
            fig_proj,
            width="stretch",
            theme=None,
            config=PLOT_CONFIG,
            alt=f"Horizontal bar chart comparing projects built under Current rule versus €400k per district at €{budget_m:.1f} million.",
        )
        right.plotly_chart(
            fig_reach,
            width="stretch",
            theme=None,
            config=PLOT_CONFIG,
            alt=f"Horizontal bar chart comparing share of voters with at least one pick at €{budget_m:.1f} million.",
        )

    budget_simulator()

    # ---- Section 4: Full summary table ----
    st.header("Side-by-side summary at €8M")
    st.dataframe(
        show,
        width="stretch",
        column_config={
            "Projects": st.column_config.NumberColumn(width="small"),
            "Districts": st.column_config.NumberColumn(width="small"),
            "≥1 pick": st.column_config.NumberColumn(format="%.1f%%", width="small"),
            "All 3": st.column_config.NumberColumn(format="%.0f%%", width="small"),
            "0 picks": st.column_config.NumberColumn(format="%d", width="small"),
            "Cost / vote": st.column_config.NumberColumn(format="€%.0f", width="small"),
        },
        alt="Summary table comparing Current rule, Strict €400k, and €400k + leftovers across projects built, districts funded, voter reach, 0-pick voters, and cost per vote.",
    )
    st.caption("Swipe the table sideways on narrow screens to view all columns.")

    st.success(
        f"Giving every district €400k first builds **{int(prop_row.Projects)} projects** instead of {int(g.Projects)}. "
        f"It reaches **{prop_row['At least 1 pick']:.1%} of voters**, cuts left-out voters from "
        f"**{int(g['Zero voters']):,} to {int(prop_row['Zero voters']):,}**, and funds **all 20 districts**. "
        f"Cost drops to **{eur(prop_row['Cost per vote'])} per vote**, with **{eur(prop_row['Unspent (€)'])}** left unspent.",
        title="The bottom line",
        icon=":material/verified:",
    )

    chapter_nav()
