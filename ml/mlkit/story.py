"""Narration: every result is explained the same way, and every topic a notebook demonstrates is recorded.

`explain` prints a small card after a result: why the step exists, what a good and a bad value look like,
what this notebook got, and the same thing in plain words. Every card, guide table or paragraph that
demonstrates topics carries an anchor (t1, t2, ...), and `where` returns topic -> anchor, so the coverage
table of the portfolio can point at the exact cell.
"""
from __future__ import annotations

import inspect
import textwrap

import pandas as pd
from IPython.display import Markdown, display

_STATE: dict = {"chapter": "", "topics": {}, "where": {}, "n": 0}


def chapter(title: str) -> None:
    """Mark the section the notebook is in; topics covered from here on are filed under it."""
    _STATE["chapter"] = title


def cover(*topics: str) -> None:
    """Record that the current section demonstrates these topics (the first mention wins)."""
    for topic in topics:
        _STATE["topics"].setdefault(topic, _STATE["chapter"])


def covered() -> dict[str, str]:
    """Topic -> section that demonstrates it."""
    return dict(_STATE["topics"])


def where() -> dict[str, str]:
    """Topic -> anchor of the output that demonstrates it ("" when it was recorded with `cover` alone)."""
    return {topic: _STATE["where"].get(topic, "") for topic in _STATE["topics"]}


def reset() -> None:
    _STATE.update(chapter="", topics={}, where={}, n=0)


def _mark(topics) -> str:
    """Record the topics and return the anchor that goes in front of the output demonstrating them."""
    if not topics:
        return ""
    _STATE["n"] += 1
    anchor = f"t{_STATE['n']}"
    for topic in topics:
        if topic not in _STATE["topics"]:
            _STATE["where"][topic] = anchor
    cover(*topics)
    return f'<a id="{anchor}"></a>\n\n'


def explain(title: str, why: str = "", good: str = "", bad: str = "", here: str = "", plain: str = "",
            topics: tuple[str, ...] | list[str] = ()) -> None:
    """Show a reading guide for the result above it, and record the topics it covers."""
    lines = [f"**{title}**", ""]
    for label, text in (("Why", why), ("Good", good), ("Bad", bad), ("Here", here), ("In plain words", plain)):
        if text:
            lines.append(f"- **{label}:** {' '.join(str(text).split())}")
    display(Markdown(_mark(topics) + "\n".join(lines)))


def guide(frame: pd.DataFrame, topics: tuple[str, ...] | list[str] = ()) -> None:
    """Show a table whose rows are topics and whose columns say what each means, good, bad and here."""
    display(Markdown(_mark(topics) + frame.to_markdown(index=False)))


def say(text: str, topics: tuple[str, ...] | list[str] = ()) -> None:
    """Show a paragraph written from computed values, so the numbers in it cannot drift from the code."""
    display(Markdown(_mark(topics) + textwrap.dedent(text).strip()))


def show_source(obj, title: str = "") -> None:
    """Print the source of a function or module that lives outside the notebook, so the reader sees the code."""
    head = f"**{title}**\n\n" if title else ""
    display(Markdown(f"{head}```python\n{inspect.getsource(obj).rstrip()}\n```"))
