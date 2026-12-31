"""Render into the replay directory without changing paper sources."""
from src.replay import PAPER
from .tables import render_tables
from .plot_main import render_main
from .plot_appendix import render_appendix


def render():
    render_tables()
    render_main()
    render_appendix()
    print('Output', PAPER / 'rendered')
