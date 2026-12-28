"""The resource types the pipeline can read, by the name used in the resource list and the manifest.

To add a type: write <type>.py with its accepts, sources, clean and metadata functions (see base.ResourceType and
video.py), and add one line below. Textbooks and other PDFs are not here: appai/cli/ingest_pdfs.py reads them page by
page.
"""

from .base import ResourceType
from .game import GAME
from .lesson import LESSON
from .quiz import QUIZ
from .video import VIDEO
from .wikipedia import WIKIPEDIA
from .worksheet import WORKSHEET

RESOURCE_TYPES: dict[str, ResourceType] = {
    "video": VIDEO,
    "wiki": WIKIPEDIA,
    "game": GAME,
    "quiz": QUIZ,
    "lesson": LESSON,
    "worksheet": WORKSHEET,
}
