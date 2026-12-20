"""Small matplotlib helpers shared by the report scripts."""

from __future__ import annotations

GRID = "#e4e3df"


def save(fig, path, **kw):
    """savefig that survives a file locked by an image viewer (Windows): retry, then *_new.png."""
    import time
    for _ in range(5):
        try:
            fig.savefig(path, **kw)
            return
        except OSError:
            time.sleep(1.0)
    alt = path.with_name(path.stem + "_new" + path.suffix)
    fig.savefig(alt, **kw)
    print(f"  {path.name} is locked (open in a viewer?) -> saved {alt.name}")


def style(ax, title=None):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if title:
        ax.set_title(title, loc="left", fontsize=10)
