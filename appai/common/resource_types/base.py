"""What every resource type gives the resource pipeline, and the parts all types share.

What: ResourceType is the plug a type fills in (which files to download, how to clean one, which metadata to add);
Source and CleanText are what its functions return; looma_metadata() is the metadata every Looma record has.
Why: the two pipeline scripts must not know how a video or a Wikipedia page is read. A new type is a new module here
and one line in __init__.py; the scripts and the other types stay as they are.
How: imported by appai/common/resource_types/<type>.py, appai/cli/fetch_resources.py and
    appai/cli/manifest_to_dataset.py. No command of its own.
Side effects: none.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from ..video_captions_metadata import LOOMA_FIELDS

BOM = "\ufeff"  # a few Looma records have a byte-order mark in their field names


class ResourceFailure(Exception):
    """A resource or file that can't be used; reason is a short code for the report."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


@dataclass(frozen=True)
class Source:
    """A file a resource may have: its path in Looma ("../content/...") and a label that names our copy ("en")."""

    path: str
    label: str


@dataclass(frozen=True)
class CleanText:
    """Clean text from a file, its language ("en" or "np") and details only this type has."""

    text: str
    lang: str
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ResourceType:
    """One kind of resource.

    folder: where its files are kept in the sample folder.
    accepts: whether a Looma record is of this kind.
    sources: the files the resource may have. Files that don't exist are skipped, but one must exist.
    clean: (file bytes, its Looma path) -> its clean text, one item per language the file holds. Raises
        ResourceFailure when the file is unusable.
    metadata: Looma record -> the metadata columns of its rows.
    """

    folder: str
    accepts: Callable[[dict], bool]
    sources: Callable[[dict], list[Source]]
    clean: Callable[[bytes, str], list[CleanText]]
    metadata: Callable[[dict], dict]


def plain_record(doc: dict) -> dict:
    """A Looma record with clean field names and its id as text."""
    record = {key.lstrip(BOM): value for key, value in doc.items()}
    return record | {"_id": str(record["_id"])}


def looma_metadata(record: dict) -> dict:
    """The metadata every type shares: title, subject, chapters, grades, file name and origin."""
    return {column: record.get(looma) for looma, column in LOOMA_FIELDS.items()}


def item_metadata(record: dict, resource_type: str) -> dict:
    """looma_metadata() plus the resource's id and type; every type except video starts its rows with this."""
    return {"item_id": record["_id"], "resource_type": resource_type, **looma_metadata(record)}
