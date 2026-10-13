"""Text in a request: none of it may hold the character NUL, because PostgreSQL cannot keep it.

The character NUL (code 0, written ``\\x00`` in Python and ``\\u0000`` in JSON) is a character like any other to
Python and to JSON, and the first version's SQLite kept it in its text without a word. PostgreSQL does not: its
text has no room for it, and a query that tries to store one, or even to look one up, is refused with an error.
Left alone, a request that carries a NUL would reach the database and be answered as a failure of the server
(500); and an expert's name with a NUL in it, once inside a session cookie, would make every change of that
session fail. Nobody types a NUL on an iPad, so a request with one was made by a program, and the right answer is
the refusal of a request that is wrong (422), given before the database is asked, saying what is wrong.

The rule is written once, here, and the web layer applies it in three places::

    RequestBody   the base of every body that the expert API and the admin API read (expert_api.py, admin_api.py,
                  through the strict StrictBody of shared.py): no text in it may hold a NUL. A JSON body that has
                  one is refused like any body of the wrong shape, 422 invalid_request, and the meta of a drawing
                  (inside a multipart form) with 422 invalid_meta; both name the field.
    has_nul       the check itself, for text that is read outside a body model: the expert's name at the login
                  (app.py: 422 invalid_annotator, so no session cookie ever carries a NUL), and the ids of an
                  address (expert_api.py and shared.py: "no such one", 404, the answer of every id that does not
                  exist)

A passcode needs no rule of its own: it is compared and kept nowhere, so a NUL in it simply makes it a wrong
passcode (401, after the same pause as any other).
"""

from pydantic import BaseModel, field_validator

NUL = "\x00"

# What a refused body says about the field, for the person who reads the answer or the log.
NUL_REFUSED = "text must not contain the character NUL (code 0)"


def has_nul(text: str) -> bool:
    """Whether ``text`` holds the character NUL."""
    return NUL in text


class RequestBody(BaseModel):
    """The base of the bodies of the requests: no text in them may hold the character NUL.

    The check is one validator of every field (``"*"``), and a subclass inherits it, so a body that is added later
    cannot forget it. It runs after the field's own validation, on a value of the right type: on text, and on the
    text inside a list (the ``box_ids`` of a links request). Numbers and booleans pass untouched. A ``ValueError``
    raised in a validator is what pydantic reports as a problem of that field, so the answer names the field
    (``body.name``, ``client_uuid``) as it does for any other problem.
    """

    @field_validator("*")
    @classmethod
    def _no_nul(cls, value):
        if any(has_nul(text) for text in _texts_in(value)):
            raise ValueError(NUL_REFUSED)
        return value


def _texts_in(value) -> list[str]:
    """The text in a field's value: the value itself if it is text, the text inside a list or a tuple, or none."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _texts_in(item)]
    return []
