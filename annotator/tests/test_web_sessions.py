"""Tests for annotator.interfaces.web.sessions: the signed tokens of the two roles, the expert and the admin.

``sessions.py`` is plain Python (no web framework), so these tests call it directly with a fixed secret and a
fixed "now". How the app uses the tokens (the cookies, the 401, the renewal) is tested in ``test_web_app.py``.

Almost every test is one of v1's ``test_auth.py``, with the role added: a token now says *who* (the name) and *as
what* (the role), and a token of one role is worth nothing as the other. v1's tests of the secret's file are not
here: the secret lives in the database now (``infrastructure/secrets.py``, tested with the migration), and this
module is handed it as bytes.
"""

import base64
import hashlib
import hmac

import pytest

from annotator.interfaces.web.sessions import (
    ADMIN,
    ADMIN_COOKIE,
    ADMIN_MAX_AGE,
    CLOCK_SKEW,
    EXPERT,
    EXPERT_COOKIE,
    EXPERT_MAX_AGE,
    RENEW_AFTER,
    make_token,
    needs_renewal,
    read_token,
)

SECRET = bytes(range(32))
OTHER_SECRET = b"another secret, also 32 bytes!!!"
NOW = 1_800_000_000.0          # any fixed moment will do: the functions are given the time
HOUR = 3600
DAY = 86400


def parts(token):
    """A token split into its two halves: the encoded text, and the signature."""
    encoded, signature = token.split(".")
    return encoded, signature


def sign(encoded, secret=SECRET):
    """The signature a token with this encoded half must carry (the same rule, written out)."""
    return hmac.new(secret, encoded.encode("ascii"), hashlib.sha256).hexdigest()


def encode(payload: bytes) -> str:
    """A payload written the way a token writes it."""
    return base64.urlsafe_b64encode(payload).decode("ascii")


def signed(payload: bytes, secret=SECRET) -> str:
    """A token with exactly this payload and a *correct* signature: what only the server could make."""
    encoded = encode(payload)
    return f"{encoded}.{sign(encoded, secret)}"


def read_as_expert(token, now=NOW, secret=SECRET):
    """``read_token`` the way the app reads the expert's cookie."""
    return read_token(token, EXPERT, secret, now, EXPERT_MAX_AGE)


def read_as_admin(token, now=NOW, secret=SECRET):
    """``read_token`` the way the app reads the admin's cookie."""
    return read_token(token, ADMIN, secret, now, ADMIN_MAX_AGE)


# --------------------------------------------------------------------------- the constants


def test_the_roles_cookies_and_lifetimes_are_those_of_the_spec():
    # Spec 7.3. The expert's cookie keeps v1's name; the admin's is its own.
    assert (EXPERT, ADMIN) == ("expert", "admin")
    assert (EXPERT_COOKIE, ADMIN_COOKIE) == ("annot_session", "annot_admin")
    assert EXPERT_MAX_AGE == 14 * DAY
    assert ADMIN_MAX_AGE == 12 * HOUR
    assert RENEW_AFTER == DAY
    assert CLOCK_SKEW == 60


# --------------------------------------------------------------------------- making tokens


def test_a_token_is_the_encoded_role_name_and_time_then_a_dot_then_the_hmac():
    token = make_token(EXPERT, "pai", SECRET, NOW)

    encoded, signature = parts(token)
    assert base64.urlsafe_b64decode(encoded) == b"expert|pai|1800000000"
    assert signature == sign(encoded)                           # HMAC-SHA256, as hex text
    assert len(signature) == 64
    assert base64.urlsafe_b64decode(parts(make_token(ADMIN, "admin", SECRET, NOW))[0]) == \
        b"admin|admin|1800000000"


def test_the_time_of_a_token_is_whole_seconds():
    encoded, _ = parts(make_token(EXPERT, "pai", SECRET, NOW + 0.75))
    assert base64.urlsafe_b64decode(encoded) == b"expert|pai|1800000000"


def test_a_token_is_made_of_cookie_safe_characters():
    # No space, comma, semicolon, quote or backslash: nothing a Cookie header would mangle.
    allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_=.")
    for role in (EXPERT, ADMIN):
        assert set(make_token(role, "Dr. João; \"o\" \\ pai, filho", SECRET, NOW)) <= allowed


@pytest.mark.parametrize("role", ["", "a|b", "|", "expert|", "|admin"])
def test_a_role_that_is_not_one_word_cannot_be_made(role):
    # The role is the first field of the payload; a "|" inside it would move every field after it.
    with pytest.raises(ValueError, match="role"):
        make_token(role, "pai", SECRET, NOW)


# --------------------------------------------------------------------------- reading tokens


@pytest.mark.parametrize("name", [
    "pai",
    "Dr. João",
    "a|b",                       # the separator inside a name must not confuse the reading
    "x|y|z|",
    "|leading",
    "  spaced out  ",
    "名前",
    "x" * 80,
    "expert|pai",                # a name that starts like a payload does
    "admin|admin|1",
])
@pytest.mark.parametrize("role, read", [(EXPERT, read_as_expert), (ADMIN, read_as_admin)])
def test_the_name_comes_back_exactly(role, read, name):
    assert read(make_token(role, name, SECRET, NOW)) == name


def test_a_token_is_good_for_14_days_and_not_a_second_longer():
    token = make_token(EXPERT, "pai", SECRET, NOW)

    assert read_as_expert(token, NOW + 1) == "pai"
    assert read_as_expert(token, NOW + 14 * DAY) == "pai"
    assert read_as_expert(token, NOW + 14 * DAY + 1) is None


def test_the_age_limit_is_the_one_that_is_given():
    token = make_token(EXPERT, "pai", SECRET, NOW)
    assert read_token(token, EXPERT, SECRET, NOW + 59, max_age=60) == "pai"
    assert read_token(token, EXPERT, SECRET, NOW + 61, max_age=60) is None


def test_a_token_dated_in_the_future_is_refused_but_a_small_clock_step_is_not():
    # Only this server makes tokens, so a token from the future means that the clock was set back.
    # A step of a few seconds (the clock being corrected) is ignored; an hour is not.
    token = make_token(EXPERT, "pai", SECRET, NOW)
    assert read_as_expert(token, NOW - 5) == "pai"
    assert read_as_expert(token, NOW - CLOCK_SKEW) == "pai"
    assert read_as_expert(token, NOW - CLOCK_SKEW - 1) is None
    assert read_as_expert(token, NOW - 3600) is None


def test_a_token_made_with_another_secret_is_refused():
    token = make_token(EXPERT, "pai", OTHER_SECRET, NOW)
    assert read_as_expert(token) is None


def test_changing_the_name_without_the_secret_does_not_work():
    # A forger who knows the format can write any name, but cannot make the signature for it.
    _, real_signature = parts(make_token(EXPERT, "filho", SECRET, NOW))
    forged_encoded = encode(b"expert|pai|1800000000")

    assert read_as_expert(f"{forged_encoded}.{real_signature}") is None


def test_changing_the_time_to_live_longer_does_not_work():
    token = make_token(EXPERT, "pai", SECRET, NOW - 20 * DAY)                    # long expired
    _, signature = parts(token)
    refreshed = encode(b"expert|pai|1800000000")

    assert read_as_expert(token) is None
    assert read_as_expert(f"{refreshed}.{signature}") is None


def test_a_single_changed_character_of_the_signature_is_enough_to_refuse_a_token():
    encoded, signature = parts(make_token(EXPERT, "pai", SECRET, NOW))
    flipped = ("0" if signature[0] != "0" else "1") + signature[1:]
    assert read_as_expert(f"{encoded}.{flipped}") is None
    assert read_as_expert(f"{encoded}.{signature.upper()}") is None   # even its case
    assert read_as_expert(f"{encoded}.{signature[:-1]}") is None      # or its length


@pytest.mark.parametrize("garbage", [
    "",
    ".",
    "no-dot-at-all",
    "a.b",
    "a.b.c",
    "..",
    "é.é",                                    # not ASCII: refused, and no crash in the comparison
    "\x00.\x00",
    "=" * 300,
    "x" * 5000 + "." + "0" * 64,
])
@pytest.mark.parametrize("role, read", [(EXPERT, read_as_expert), (ADMIN, read_as_admin)])
def test_garbage_is_refused_without_raising(role, read, garbage):
    assert read(garbage) is None


def test_a_correctly_signed_token_with_a_broken_body_is_refused_too():
    # Cannot happen with tokens made by make_token, but the signature is the only thing that
    # was checked up to here, so the reading must not trust the body because of it.
    payloads = [
        b"no separator",
        b"expert|pai|not-a-number",
        b"expert|pai|1800000000|",         # nothing after the last "|": no time
        b"\xff\xfe|1800000000",
        b"expert|\xff\xfe|1800000000",     # a name that is not text
        b"expert|1800000000",              # a role and a time, and no name between them
        b"expert",
        b"",
        b"||",
    ]
    tokens = [signed(payload) for payload in payloads]
    not_base64 = "not base64 at all!"
    tokens.append(f"{not_base64}.{sign(not_base64)}")      # signed as it is, without being encoded
    for token in tokens:
        assert read_as_expert(token) is None, token
        assert read_as_admin(token) is None, token


def test_a_token_of_the_old_format_is_refused():
    # Version 1 wrote "name|time", without a role, and signed it with a secret of its own. Even signed with
    # this secret, such a token has no role in it, so it opens nothing: the iPad logs in once, again.
    old = signed(b"pai|1800000000")
    assert read_as_expert(old) is None
    assert read_as_admin(old) is None
    assert not needs_renewal(signed(b"pai|1700000000"), SECRET, NOW)


# --------------------------------------------------------------------------- the two roles


def test_an_expert_token_is_not_an_admin_token_and_back():
    expert = make_token(EXPERT, "pai", SECRET, NOW)
    admin = make_token(ADMIN, "pai", SECRET, NOW)          # (the same name, on purpose)

    assert read_as_expert(expert) == "pai"
    assert read_as_admin(admin) == "pai"
    assert read_as_admin(expert) is None
    assert read_as_expert(admin) is None
    # Whatever lifetime is asked for, the role decides first.
    assert read_token(expert, ADMIN, SECRET, NOW, EXPERT_MAX_AGE) is None
    assert read_token(admin, EXPERT, SECRET, NOW, ADMIN_MAX_AGE) is None


def test_the_role_cannot_be_changed_without_the_secret():
    # Writing "admin" in the place of "expert" is easy; the signature then no longer fits.
    encoded, signature = parts(make_token(EXPERT, "pai", SECRET, NOW))
    forged = encode(b"admin|pai|1800000000")

    assert read_as_admin(f"{forged}.{signature}") is None
    assert read_as_admin(f"{forged}.{sign(forged, OTHER_SECRET)}") is None


def test_a_name_that_looks_like_a_role_does_not_change_the_role():
    # The role is the first field, whatever the name holds.
    token = make_token(EXPERT, "admin|pai", SECRET, NOW)

    assert read_as_expert(token) == "admin|pai"
    assert read_as_admin(token) is None


def test_an_admin_token_lasts_12_hours():
    token = make_token(ADMIN, "admin", SECRET, NOW)

    assert read_as_admin(token, NOW + 1) == "admin"
    assert read_as_admin(token, NOW + 12 * HOUR) == "admin"
    assert read_as_admin(token, NOW + 12 * HOUR + 1) is None
    # The same token is not "good for 14 days" because the expert's is: the app reads it with 12 hours.
    assert read_token(token, ADMIN, SECRET, NOW + 13 * HOUR, EXPERT_MAX_AGE) == "admin"
    assert ADMIN_MAX_AGE < EXPERT_MAX_AGE


# --------------------------------------------------------------------------- renewing a session


def test_a_session_that_is_used_is_renewed_once_its_token_is_more_than_a_day_old():
    # The server then sends a new cookie, so a session ends only after 14 days without use.
    assert not needs_renewal(make_token(EXPERT, "pai", SECRET, NOW - 3600), SECRET, NOW)
    assert not needs_renewal(make_token(EXPERT, "pai", SECRET, NOW - DAY), SECRET, NOW)
    assert needs_renewal(make_token(EXPERT, "pai", SECRET, NOW - DAY - 1), SECRET, NOW)
    assert needs_renewal(make_token(EXPERT, "pai", SECRET, NOW - 13 * DAY), SECRET, NOW)


def test_only_a_good_token_is_renewed():
    expired = make_token(EXPERT, "pai", SECRET, NOW - 15 * DAY)
    encoded, signature = parts(make_token(EXPERT, "pai", SECRET, NOW - 2 * DAY))
    tampered = f"{encoded}.{'0' if signature[0] != '0' else '1'}{signature[1:]}"

    assert not needs_renewal(expired, SECRET, NOW)
    assert not needs_renewal(tampered, SECRET, NOW)
    assert not needs_renewal(make_token(EXPERT, "pai", OTHER_SECRET, NOW - 2 * DAY), SECRET, NOW)
    assert not needs_renewal("garbage", SECRET, NOW)


def test_an_admin_token_is_never_renewed():
    # "The admin session lasts 12 hours and is never renewed." The rule is the expert's, so it asks
    # for the expert's role: an admin token that is old enough to be renewed (it would be, as an
    # expert's) is not.
    assert not needs_renewal(make_token(ADMIN, "admin", SECRET, NOW - HOUR), SECRET, NOW)
    assert not needs_renewal(make_token(ADMIN, "admin", SECRET, NOW - 11 * HOUR), SECRET, NOW)
    assert not needs_renewal(make_token(ADMIN, "admin", SECRET, NOW - 2 * DAY), SECRET, NOW)
    assert needs_renewal(make_token(EXPERT, "admin", SECRET, NOW - 2 * DAY), SECRET, NOW)   # the same age
