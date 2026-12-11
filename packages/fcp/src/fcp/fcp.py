"""
This module contains the main training loop for performing fictitious co-play.

After the individual agents are trained, they are loaded into a self-play environment
where this agent will be trained against the pool of other agents until it is great
at playing with partners of all skill levels.
"""

from dataclasses import dataclass

from dataclasses_json import dataclass_json


