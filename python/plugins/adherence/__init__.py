"""Inhaler adherence and technique models.

Two locally trained models:

* ``adherence_v1`` - a log-mel CNN that recognises the inhaler sounds
  (actuation, inhalation, exhalation),
* ``adherence_technique_v1`` - a tiny MLP that estimates the peak
  inspiratory flow of an inhalation from its acoustic envelope.
"""

from __future__ import annotations

__all__ = ["register_adherence_plugin"]


def register_adherence_plugin(*args, **kwargs):
    """Register the adherence plugin with the global registry."""
    from plugins.adherence.plugin import register_adherence_plugin as _register

    return _register(*args, **kwargs)
