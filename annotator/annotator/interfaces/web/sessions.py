"""Sessions: how the server knows who is asking, and in what role.

The passcode keeps casual visitors of the home network out; it is not meant to stand against a
determined attacker. A person types it once, and if it is right the server answers with a *cookie*
that holds a session token, and from then on the browser sends the cookie with every request. This
module makes and checks those tokens; it is plain Python and knows nothing about web servers, which
is what makes it easy to test. (``annotator.interfaces.web.app`` sets the cookies and refuses the
requests that come without a good one.)

**Two roles, two cookies.** There are two kinds of people, and each has a passcode, a cookie and a
lifetime of its own::

    role     who                          cookie         the session ends
    expert   the dentist, on the iPad     annot_session  14 days after the last use (see below)
    admin    whoever runs it, on the Mac  annot_admin    12 hours after the login, whatever is done

The admin can create projects, back up and delete; the expert only draws. A token must therefore
never work as the other role's. Two things keep them apart. The cookies have different names, and the
server looks for the right one. And the role is written *inside* the token, under the signature, so
even the expert's token copied by hand into the admin's cookie opens nothing: it says "expert", and
nobody can change that to "admin" without the secret.

**A session that is used does not end (the expert's).** A token is good for 14 days
(``EXPERT_MAX_AGE``), but once it is more than a day old (``RENEW_AFTER``) the server answers the next
request with a new cookie, made then (``needs_renewal`` says when). So the passcode is asked for again
only after 14 days in which the app was not opened at all, and the expert, who must not need technical
help after the first day, is not locked out every two weeks. The admin's session is never renewed: it
is a short, deliberate visit, and 12 hours (``ADMIN_MAX_AGE``) after the passcode was typed it is over.

**The token** says in what role and for whom it was made, and when, and carries a signature::

    token = urlsafe_b64(role + "|" + name + "|" + issued_at) + "." + hmac_sha256_hex(secret, left half)

For an expert the name is the annotator's ("Dr. João"), which is whom the work is recorded for. The
admin types no name, so an admin token carries the word ``admin`` there.

**Why the server keeps no session table.** It does not have to. Anyone can read the role and the name
in a token (base64 is a way of writing bytes as text, not a lock), but nobody can write a token for
another role, another name or a later time, because the signature depends on a ``secret`` that only the
server knows. A changed token fails the check, and a token that checks out was made by the server, so
it is enough to look at it. There is nothing to store, nothing to clean up, and a restart of the server
forgets nobody. ``issued_at`` is in whole seconds. The role is the first field and the time is whatever
follows the last ``|``, so the name may contain a ``|``.

**The secret** is 32 random bytes that the migration puts in the database (the table ``app_secrets``,
read by ``annotator.infrastructure.secrets``); this module is simply given them. They are kept in the
database, and not made anew at every start, so that a restart of the server does not log anybody out,
and they are saved with the backups, so the sessions come back after a restore as well. The secret does
not depend on the passcodes either: a program that starts with a different passcode still welcomes the
iPad that holds a good cookie. To log everybody out, replace the secret in the database and start the
server again: a running server keeps the secret it read when it started.
"""

import base64
import hashlib
import hmac
from typing import NamedTuple

# The two roles, as they are written in a token.
EXPERT = "expert"
ADMIN = "admin"

# The cookies that hold the tokens, and how long a session lasts, in seconds.
EXPERT_COOKIE = "annot_session"
ADMIN_COOKIE = "annot_admin"
EXPERT_MAX_AGE = 14 * 86400
ADMIN_MAX_AGE = 12 * 3600

# An expert's token older than this (a day, in seconds) is replaced by a new one when it is used, so a
# session that is used never runs out; and the new cookie is sent at most once a day, not with every answer.
RENEW_AFTER = 86400

# A token dated this many seconds in the future is still taken: the clock of the computer may be
# corrected by a few seconds. Only the server makes tokens, so a token from further ahead means
# the clock was set back, and it is refused.
CLOCK_SKEW = 60


def make_token(role: str, name: str, secret: bytes, now: float) -> str:
    """Make the token that proves that ``name`` typed the passcode of ``role`` at time ``now``.

    ``now`` is a time in seconds as ``time.time()`` gives it; it is kept in whole seconds. The
    token is made of letters, digits and ``-_=.`` only, so it can sit in a cookie as it is. The
    ``role`` is one word (``EXPERT`` or ``ADMIN``): a ``|`` in it would move the fields that come after
    it, so a role that is empty or has one is refused (``ValueError``). The name may be anything.
    """
    if not role or "|" in role:
        raise ValueError(f"a role is a single word without '|', not {role!r}")
    payload = f"{role}|{name}|{int(now)}".encode("utf-8")
    encoded = base64.urlsafe_b64encode(payload).decode("ascii")
    return f"{encoded}.{_sign(encoded, secret)}"


def read_token(token: str, role: str, secret: bytes, now: float, max_age: float) -> str | None:
    """Return the name in ``token`` if it is a good token of ``role``, or ``None`` if it cannot be trusted.

    ``None`` is the answer for everything that is wrong with a token: it was not made with this
    ``secret`` or was changed in any way (the signature does not match), it is not in the form that
    ``make_token`` makes, it was made for another role (an expert's token read as the admin's, or the other
    way round), it is older than ``max_age`` seconds (``EXPERT_MAX_AGE`` or ``ADMIN_MAX_AGE``: how long a
    session lasts is the caller's to say, since it depends on the role), or it is dated further in the
    future than ``CLOCK_SKEW``. It never raises for a bad token, whatever the bytes of the cookie were,
    since the cookie comes from outside.

    The signature is checked first and the contents only after it: nothing in a token is read
    as long as it is not known to be ours.
    """
    session = _checked(token, secret, now, max_age)
    return session.name if session is not None and session.role == role else None


def needs_renewal(token: str, secret: bytes, now: float) -> bool:
    """Whether ``token`` is a good expert token made more than ``RENEW_AFTER`` seconds ago.

    The server then answers with a new cookie, made at ``now`` (see the top of this module). A token that
    is not good (``read_token`` gives ``None`` for it) is never renewed: it is refused. Neither is an
    admin's, however old it is: that session is never renewed.
    """
    session = _checked(token, secret, now, EXPERT_MAX_AGE)
    return session is not None and session.role == EXPERT and session.age > RENEW_AFTER


class _Session(NamedTuple):
    """What a token that can be trusted says: the role and the name it was made for, and how old it is."""

    role: str
    name: str
    age: float          # in seconds; a little below 0 for a token dated slightly in the future


def _checked(token: str, secret: bytes, now: float, max_age: float) -> _Session | None:
    """The role, the name and the age of a token that can be trusted, else ``None``.

    The checks of ``read_token``, except the role: the signature first, then the form, then the age.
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
        # The role is what comes before the first "|" and the time is what comes after the last one, so the
        # name between them may hold any number of "|". (With no "|" at all, or with only one, there is no
        # last separator left in ``rest``: the token is not in the form ``make_token`` makes.)
        role, _, rest = payload.partition("|")
        name, last_separator, issued_at = rest.rpartition("|")
        age = now - int(issued_at)
    except ValueError:      # not base64, not text, or no whole number of seconds after the last "|"
        return None
    if not last_separator or not -CLOCK_SKEW <= age <= max_age:
        return None
    return _Session(role, name, age)


def _sign(encoded: str, secret: bytes) -> str:
    """The signature of the left half of a token: HMAC-SHA256 of its text, as hex."""
    return hmac.new(secret, encoded.encode("utf-8", "replace"), hashlib.sha256).hexdigest()
