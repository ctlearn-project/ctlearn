"""
Adaptive ASCII banner for CTLearn CLI tools.
"""

from __future__ import annotations

from typing import Self

from rich.align import Align
from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.text import Text

from .palette import CTLEARN_BLUE, CTLEARN_CYAN, CTLEARN_GREY, CTLEARN_YELLOW
from .progress import console as default_console

DEFAULT_BANNER = r"""
             *             
            /|\            
           / * \           
          / /|\ \          
         : / | \ :         
        : /  |  \ :        
       :  .-[O]-.  :       
      :  /   |   \  :      
     .++/+---+---+\++.     
    +++++++++++++++++++    
    +++++++[===]+++++++    
     +++++++++++++++++     
      \+++++++++++++/      
         \___|___/         
        =====^=====        
"""

#: Half-scale Cherenkov telescope/shower art for narrow terminals.
SMALL_BANNER = r"""
      *      
     /|\     
    :/*\:    
   : [O] :   
  .++|+|++.  
  +++++++++  
   \+++++/   
   ===^===   
"""

DEFAULT_TITLE = "CTLearn: Deep Learning for Cherenkov Telescope Data"


def _art_lines(text: str) -> list[str]:
    """Return ASCII art lines without surrounding blank lines."""
    return text.strip("\n").splitlines()


def _is_interactive_console(console: Console) -> bool:
    """Return True when ``console`` targets an interactive terminal or notebook."""
    if console.is_jupyter:
        return True
    if not console.is_terminal:
        return False
    # Allow explicit Console(force_terminal=True) in test runners even when TERM=dumb.
    if getattr(console, "_force_terminal", None) is True:
        return True
    return not console.is_dumb_terminal


def _banner(
    console: Console,
    text: str,
    title: str,
    small_text: str = SMALL_BANNER,
) -> RenderableType:
    """
    Build the banner renderable suited to ``console`` width and capabilities.

    - Wide interactive terminals: full telescope/shower art inside a titled panel.
    - Narrow interactive terminals: full or small art with wrapped description.
    - Pipes, CI logs, ``TERM=dumb``, or ultra-narrow terminals: single-line title.
    """
    name, _, description = title.partition(": ")
    title_line = Text.assemble(
        (name, f"bold {CTLEARN_CYAN}"),
        (title[len(name) :], ""),
    )
    if not _is_interactive_console(console):
        return title_line

    for art in (_art_lines(text), _art_lines(small_text)):
        if art and console.width >= max(len(line) for line in art) + 4:
            break
    else:
        return title_line

    rich_text = Text("\n".join(art), no_wrap=True)
    rich_text.highlight_regex(r"\*", CTLEARN_YELLOW)
    rich_text.highlight_regex(r"[:/\\|.\-]", CTLEARN_CYAN)
    rich_text.highlight_regex(r"\+", CTLEARN_BLUE)
    rich_text.highlight_regex(r"[\[\]O=_^]", CTLEARN_GREY)

    if console.width >= len(title) + 6 or not description:
        content: RenderableType = Align.center(rich_text)
        panel_title = title
    else:
        content = Group(
            Align.center(rich_text),
            Text(""),
            Text(description, justify="center"),
        )
        panel_title = name

    return Align.center(
        Panel(
            content,
            title=f"[bold {CTLEARN_CYAN}]{panel_title}[/]",
            expand=False,
            border_style=CTLEARN_BLUE,
        )
    )


class BannerManager:
    """
    Singleton manager ensuring the CTLearn banner prints at most once per process.
    """

    _instance: BannerManager | None = None

    def __new__(cls) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._printed = False
        return cls._instance

    def print_once(
        self,
        console: Console | None = None,
        text: str = DEFAULT_BANNER,
        title: str = DEFAULT_TITLE,
        small_text: str = SMALL_BANNER,
    ) -> None:
        """Print the banner if it has not yet been printed by this singleton."""
        if self._printed:
            return
        target_console = console if console is not None else default_console
        target_console.print(_banner(target_console, text, title, small_text))
        self._printed = True

    def reset(self) -> None:
        """Reset singleton printed state (primarily for tests)."""
        self._printed = False


def print_banner(
    console: Console | None = None,
    text: str = DEFAULT_BANNER,
    title: str = DEFAULT_TITLE,
    small_text: str = SMALL_BANNER,
) -> None:
    """
    Print the CTLearn banner at most once per process using :class:`BannerManager`.

    Parameters
    ----------
    console : rich.console.Console, optional
        Rich console to print to (defaults to the shared stderr console).
    text : str, optional
        Full-size ASCII art.
    title : str, optional
        Panel border title.
    small_text : str, optional
        Compact ASCII art fallback for narrow interactive terminals.
    """
    BannerManager().print_once(
        console=console,
        text=text,
        title=title,
        small_text=small_text,
    )
