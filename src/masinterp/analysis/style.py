"""House style for plots (rules: docs/figures.md).

The same colours and line width are used by the TikZ diagrams (figures/style/figstyle.tex).
matplotlib is imported only inside `apply_style`, so this module imports without it.

    from masinterp.analysis import style
    style.apply_style("paper")
    fig, ax = plt.subplots(figsize=(style.WIDTH_IN["page"], 2.5))
    ax.plot(x, y, color=style.agent_color(1))
"""

from __future__ import annotations

# ---- Colours: Wong (2011), "Points of view: Color blindness", Nature Methods 8:441 (Okabe-Ito).
# Agents 1, 2, 3: lines and markers.
AGENT_COLORS: tuple[str, str, str] = ("#0072B2", "#E69F00", "#009E73")
# Darker variants for text on white.
AGENT_TEXT_COLORS: tuple[str, str, str] = ("#0072B2", "#9A6A00", "#00785A")
# The unit we follow (key fact, deleted unit), errors, the second series of a comparison.
KEY = "#D55E00"
MECHANISM = "#CC79A7"  # model internals (phase 2)
INK = "#000000"  # text, axes, outlines, arrows
MUTED = "#5C5C5C"  # secondary text, reference lines
TAB = "#E3E3E3"  # panel title tabs (diagrams)
SURFACE = "#F5F5F5"  # panel background (diagrams)
NEUTRAL = "#BDBDBD"  # a unit that belongs to no agent

# ---- Tints: an agent colour mixed with white.
TINT_BOX = 0.14  # boxes in diagrams
TINT_NODE = 0.30  # agent nodes in interaction graphs

# ---- Geometry and type.
LINE_WIDTH_PT = 0.8  # every outline, axis and arrow
DATA_LINE_WIDTH_PT = 1.6  # data lines in plots
FONT_FAMILY: tuple[str, ...] = (
    "TeX Gyre Heros",
    "Helvetica",
    "Arial",
    "Nimbus Sans",
    "DejaVu Sans",
)
# base, small and smallest text sizes (pt) at the size of use
SIZES: dict[str, tuple[float, float, float]] = {"paper": (9, 8, 7), "slides": (24, 20, 18)}
WIDTH_IN: dict[str, float] = {"column": 3.5, "page": 7.2, "slide": 13.33}


def tint(hex_color: str, fraction: float) -> str:
    """Mix `hex_color` with white: `fraction` = 1 gives the colour, 0 gives white."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    h = hex_color.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"expected #RRGGBB, got {hex_color!r}")
    rgb = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return "#" + "".join(f"{round(c * fraction + 255 * (1 - fraction)):02X}" for c in rgb)


def agent_color(agent_id: int, *, text: bool = False) -> str:
    """Colour of agent `agent_id` (1-based, as in docs/method.md)."""
    if not 1 <= agent_id <= len(AGENT_COLORS):
        raise ValueError(f"agent_id must be in 1..{len(AGENT_COLORS)}, got {agent_id}")
    return (AGENT_TEXT_COLORS if text else AGENT_COLORS)[agent_id - 1]


def apply_style(context: str = "paper") -> None:
    """Set matplotlib rcParams for the house style. `context` is "paper" or "slides"."""
    import matplotlib as mpl
    from cycler import cycler

    base, small, smallest = SIZES[context]
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": list(FONT_FAMILY),
            "font.size": base,
            "axes.titlesize": base,
            "axes.labelsize": base,
            "legend.fontsize": small,
            "xtick.labelsize": smallest,
            "ytick.labelsize": smallest,
            "axes.titlelocation": "left",
            "axes.titleweight": "regular",
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.linewidth": LINE_WIDTH_PT,
            "xtick.major.width": LINE_WIDTH_PT,
            "ytick.major.width": LINE_WIDTH_PT,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.prop_cycle": cycler(color=list(AGENT_COLORS)),
            "lines.linewidth": DATA_LINE_WIDTH_PT,
            "lines.markersize": 5,
            "legend.frameon": False,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
