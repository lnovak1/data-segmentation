"""Sessions: how the server knows that a request comes from someone who typed the passcode.

The passcode keeps casual visitors of the home network out; it is not meant to stand against a
determined attacker. The expert types it once, together with his name, on the iPad. If it is
right the server answers with a *cookie* that holds a session token, and from then on the browser
sends the cookie with every request. This module makes and checks those tokens; it is plain
Python and knows nothing about web servers, which is what makes it easy to test.
(``annotator.server`` sets the cookie and refuses the requests that come without a good one.)

**A session that is used does not end.** A token is good for 14 days, but once it is more than
a day old (``RENEW_AFTER``) the server answers the next request with a new cookie, made then
(``needs_renewal`` says when). So the passcode is asked for again only after 14 days in which the
app was not opened at all, and the expert, who must not need technical help after the first day,
is not locked out every two weeks.

**The token** says who the annotator is and when the token was issued, and carries a signature::

    token = urlsafe_b64(annotator + "|" + issued_at) + "." + hmac_sha256_hex(secret, left half)

The server remembers nothing about sessions. It does not have to: anyone can read the name in a
token (base64 is a way of writing bytes as text, not a lock), but nobody can write a token for
another name or a later time, because the signature depends on a ``secret`` that only the server
knows. A changed token fails the check. ``issued_at`` is in whole seconds, and a token is good
for 14 days after it. The name may contain a ``|``: the time is whatever follows the last one.

**The secret** is 32 random bytes kept in ``<projects folder>/.secret``, readable only by the user
who runs the server. It is in a file, not made anew at every start, so that a restart of the
server does not log the expert out. It does not depend on the passcode either: ``serve`` makes a
new random passcode at every start unless it is given one, and the iPad must still be welcome. To
log everybody out, delete ``.secret`` and start the server again: a running server keeps the
secret it read when it started.
"""

import base64
import hashlib
import hmac
import os
import secrets
from pathlib import Path

# The file with the secret, inside the projects folder (which ``list_projects`` knows to skip).
SECRET_FILE = ".secret"
SECRET_BYTES = 32

# The cookie that holds the token, and how long a session lasts: 14 days, in seconds.
COOKIE_NAME = "annot_session"
SESSION_MAX_AGE = 14 * 86400

# A token older than this (a day, in seconds) is replaced by a new one when it is used, so a session
# that is used never runs out; and the new cookie is sent at most once a day, not with every answer.
RENEW_AFTER = 86400

# A token dated this many seconds in the future is still taken: the clock of the computer may be
# corrected by a few seconds. Only the server makes tokens, so a token from further ahead means
# the clock was set back, and it is refused.
CLOCK_SKEW = 60


def load_or_create_secret(root: Path) -> bytes:
    """Return the secret of the server, reading ``<root>/.secret`` or making it the first time.

    A new secret is ``SECRET_BYTES`` (32) random bytes from the operating system's source of
    randomness, written to the file with mode 0600 (read and write for the owner only; the mode
    is given when the file is made, so it is never readable by others, not even for an instant).
    The folder is made if it is missing. A file that is shorter than 32 bytes (an interrupted
    write, or an empty file made by hand) is not used as a key, since anyone could guess a
    short one: it is replaced, which only logs everybody out.

    Two servers started at the very same moment on a new folder could each make a secret, and the
    one written last wins; the other one's cookies stop working when it restarts. With one
    person and one server that cannot happen.
    """
    path = Path(root) / SECRET_FILE
    try:
        secret = path.read_bytes()
    except FileNotFoundError:
        secret = b""
    if len(secret) >= SECRET_BYTES:
        return secret

    path.parent.mkdir(parents=True, exist_ok=True)
    secret = secrets.token_bytes(SECRET_BYTES)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        # A file that was there before keeps its old mode (the mode above is only for new
        # files), so it is set again, before the secret goes in.
        os.chmod(path, 0o600)
        stream.write(secret)
    return secret


def make_session(annotator: str, secret: bytes, now: float) -> str:
    """Make the token that proves that ``annotator`` typed the passcode at time ``now``.

    ``now`` is a time in seconds as ``time.time()`` gives it; it is kept in whole seconds. The
    token is made of letters, digits and ``-_=.`` only, so it can sit in a cookie as it is.
    """
    payload = f"{annotator}|{int(now)}".encode("utf-8")
    encoded = base64.urlsafe_b64encode(payload).decode("ascii")
    return f"{encoded}.{_sign(encoded, secret)}"


def read_session(token: str, secret: bytes, now: float,
                 max_age: float = SESSION_MAX_AGE) -> str | None:
    """Return the annotator named in ``token``, or ``None`` if the token cannot be trusted.

    ``None`` is the answer for everything that is wrong with a token: it was not made with this
    ``secret`` or was changed in any way (the signature does not match), it is not in the form
    that ``make_session`` makes, it is older than ``max_age`` seconds (default 14 days), or it is
    dated further in the future than ``CLOCK_SKEW``. It never raises for a bad token, whatever
    the bytes of the cookie were, since the cookie comes from outside.

    The signature is checked first and the contents only after it: nothing in a token is read
    as long as it is not known to be ours.
    """
    session = _checked(token, secret, now, max_age)
    return None if session is None else session[0]


def needs_renewal(token: str, secret: bytes, now: float) -> bool:
    """Whether ``token`` is a good session token made more than ``RENEW_AFTER`` seconds ago.

    The server then answers with a new cookie, made at ``now`` (see the top of this module). A
    token that is not good (``read_session`` gives ``None`` for it) is never renewed: it is refused.
    """
    session = _checked(token, secret, now, SESSION_MAX_AGE)
    return session is not None and session[1] > RENEW_AFTER


def _checked(token: str, secret: bytes, now: float, max_age: float) -> tuple[str, float] | None:
    """``(annotator, age in seconds)`` of a token that can be trusted, else ``None``.

    The checks of ``read_session``: the signature first, then the form, then the age.
    """
    encoded, dot, signature = token.rpartition(".")
    if not dot:
        return None
    # ``compare_digest`` takes the same time whether the first character is wrong or the last
    # (an ordinary ``==`` stops at the first difference, and the time it takes could be used to
    # guess a signature one character at a time). It is given bytes because for text it refuses
    # characters that are not ASCII, which a cookie can hold.
    expected = _sign(encoded, secret).encode("ascii")
    if not hmac.compare_digest(signature.encode("utf-8", "replace"), expected):
        return None

    try:
        payload = base64.b64decode(encoded, altchars=b"-_", validate=True).decode("utf-8")
        annotator, separator, issued_at = payload.rpartition("|")
        age = now - int(issued_at)
    except ValueError:      # not base64, not text, or no whole number of seconds after the "|"
        return None
    if not separator or not -CLOCK_SKEW <= age <= max_age:
        return None
    return annotator, age


def _sign(encoded: str, secret: bytes) -> str:
    """The signature of the left half of a token: HMAC-SHA256 of its text, as hex."""
    return hmac.new(secret, encoded.encode("utf-8", "replace"), hashlib.sha256).hexdigest()
