"""``mosaic features`` sub-app: list | describe | define | helpers | help.

``list`` and ``describe`` are schema-driven feature discovery, ``define`` stores
a feature's source in a dataset, ``helpers`` lists the helper files of the stored
definitions, and ``help`` prints a parameter's help card.
"""

from __future__ import annotations

import typer

from mosaic.cli.features.define import define_command
from mosaic.cli.features.describe import describe_command
from mosaic.cli.features.help import help_command
from mosaic.cli.features.helpers import helpers_command
from mosaic.cli.features.list import list_command

features_app = typer.Typer(
    name="features",
    help="Discover features and their parameter schemas.",
    no_args_is_help=True,
    add_completion=False,
)

_ = features_app.command(name="list")(list_command)
_ = features_app.command(name="describe")(describe_command)
_ = features_app.command(name="define")(define_command)
_ = features_app.command(name="helpers")(helpers_command)
_ = features_app.command(name="help")(help_command)
