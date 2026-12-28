"""The names our records use for the fields of a Looma activity, the same for every resource type.

Why: shared code and the code of one type both need these names, so neither has to import the other.
Side effects: none.
"""

# Looma activity field -> record field
LOOMA_FIELDS = {
    "fn": "fn",            # file name, e.g. GcjgWov7mTM.mp4
    "fp": "fp",            # file path on the Looma server
    "dn": "title",         # display name
    "ndn": "title_np",     # Nepali display name
    "key1": "subject",     # e.g. Science
    "key2": "category",    # e.g. Biology
    "key3": "topic",       # e.g. heredity-and-genetics
    "key4": "subtopic",    # e.g. DNA
    "ch_id": "ch_id",      # chapters, e.g. ["10S04"] = class 10 Science chapter 4
    "cl_lo": "class_lo",   # lowest class level
    "cl_hi": "class_hi",   # highest class level
    "lang": "lang",
    "youtube": "youtube",  # YouTube id, when the video came from YouTube
    "src": "src",
}
