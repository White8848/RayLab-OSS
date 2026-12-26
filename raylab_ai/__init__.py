"""RayLab automation API. No Qt imports or implicit startup simulation."""

from .project import source, open_flat, check, compile_project, summary
from .runner import run
from .study import study
