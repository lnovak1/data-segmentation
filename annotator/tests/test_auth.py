"""Tests for annotator.auth: the secret that signs sessions, and the session tokens themselves.

``auth.py`` is plain Python (no web framework), so these tests call it directly with a fixed
secret and a fixed "now". How the server uses the tokens (the cookie, the 401) is tested in
``test_api.py``.
"""

import base64
import hashlib
import hmac
import stat

import pytest

from annotator.auth import load_or_create_secret, make_session, needs_renewal, read_session

SECRET = bytes(range(32))
NOW = 1_800_000_000.0          # any fixed moment will do: the functions are given the time
DAY = 86400


def parts(token):
    """A token split into its two halves: the encoded text, and the signature."""
    encoded, signature = token.split(".")
    return encoded, signature


def sign(encoded, secret=SECRET):
    """The signature a token with this encoded half must carry (the same rule, written out)."""
    return hmac.new(secret, encoded.encode("ascii"), hashlib.sha256).hexdigest()


# --------------------------------------------------------------------------- the secret


def test_a_new_secret_has_32_random_bytes_and_is_readable_only_by_its_owner(tmp_path):
    secret = load_or_create_secret(tmp_path)

    assert isinstance(secret, bytes) and len(secret) == 32
    path = tmp_path / ".secret"
    assert path.read_bytes() == secret
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_the_secret_is_kept_between_calls(tmp_path):
    # This is what makes a session survive a restart of the server: the next run reads the
    # same bytes and so accepts the cookie that the iPad still holds.
    first = load_or_create_secret(tmp_path)
    assert load_or_create_secret(tmp_path) == first


def test_two_folders_get_two_different_secrets(tmp_path):
    assert load_or_create_secret(tmp_path / "a") != load_or_create_secret(tmp_path / "b")


def test_the_folder_is_made_when_it_is_missing(tmp_path):
    secret = load_or_create_secret(tmp_path / "not" / "there" / "yet")
    assert (tmp_path / "not" / "there" / "yet" / ".secret").read_bytes() == secret


def test_a_secret_cut_short_is_replaced_by_a_full_one(tmp_path):
    # A file that is too short (an interrupted write, or an empty file made by hand) must never
    # be used as a key: anyone could guess it. Replacing it only logs everybody out.
    path = tmp_path / ".secret"
    path.write_bytes(b"short")
    path.chmod(0o644)

    secret = load_or_create_secret(tmp_path)

    assert len(secret) == 32 and secret != b"short"
    assert path.read_bytes() == secret
    assert stat.S_IMODE(path.stat().st_mode) == 0o600           # and made private again


# --------------------------------------------------------------------------- making tokens


def test_a_token_is_the_encoded_name_and_time_then_a_dot_then_the_hmac():
    token = make_session("pai", SECRET, NOW)

    encoded, signature = parts(token)
    assert base64.urlsafe_b64decode(encoded) == b"pai|1800000000"
    assert signature == sign(encoded)                           # HMAC-SHA256, as hex text
    assert len(signature) == 64


def test_the_time_of_a_token_is_whole_seconds():
    encoded, _ = parts(make_session("pai", SECRET, NOW + 0.75))
    assert base64.urlsafe_b64decode(encoded) == b"pai|1800000000"


def test_a_token_is_made_of_cookie_safe_characters():
    # No space, comma, semicolon, quote or backslash: nothing a Cookie header would mangle.
    token = make_session("Dr. João; \"o\" \\ pai, filho", SECRET, NOW)
    assert set(token) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_=.")


# --------------------------------------------------------------------------- reading tokens


@pytest.mark.parametrize("name", [
    "pai",
    "Dr. João",
    "a|b",                       # the separator inside a name must not confuse the reading
    "x|y|z|",
    "  spaced out  ",
    "名前",
    "x" * 80,
])
def test_the_name_comes_back_exactly(name):
    assert read_session(make_session(name, SECRET, NOW), SECRET, NOW) == name


def test_a_token_is_good_for_14_days_and_not_a_second_longer():
    token = make_session("pai", SECRET, NOW)

    assert read_session(token, SECRET, NOW + 1) == "pai"
    assert read_session(token, SECRET, NOW + 14 * DAY) == "pai"
    assert read_session(token, SECRET, NOW + 14 * DAY + 1) is None


def test_the_age_limit_can_be_given():
    token = make_session("pai", SECRET, NOW)
    assert read_session(token, SECRET, NOW + 59, max_age=60) == "pai"
    assert read_session(token, SECRET, NOW + 61, max_age=60) is None


def test_a_token_dated_in_the_future_is_refused_but_a_small_clock_step_is_not():
    # Only this server makes tokens, so a token from the future means that the clock was set back.
    # A step of a few seconds (the clock being corrected) is ignored; an hour is not.
    token = make_session("pai", SECRET, NOW)
    assert read_session(token, SECRET, NOW - 5) == "pai"
    assert read_session(token, SECRET, NOW - 3600) is None


def test_a_token_made_with_another_secret_is_refused():
    token = make_session("pai", b"another secret, also 32 bytes!!!", NOW)
    assert read_session(token, SECRET, NOW) is None


def test_changing_the_name_without_the_secret_does_not_work():
    # A forger who knows the format can write any name, but cannot make the signature for it.
    real = make_session("filho", SECRET, NOW)
    _, real_signature = parts(real)
    forged_encoded = base64.urlsafe_b64encode(b"pai|1800000000").decode("ascii")

    assert read_session(f"{forged_encoded}.{real_signature}", SECRET, NOW) is None


def test_changing_the_time_to_live_longer_does_not_work():
    token = make_session("pai", SECRET, NOW - 20 * DAY)                    # long expired
    _, signature = parts(token)
    refreshed = base64.urlsafe_b64encode(b"pai|1800000000").decode("ascii")

    assert read_session(token, SECRET, NOW) is None
    assert read_session(f"{refreshed}.{signature}", SECRET, NOW) is None


def test_a_single_changed_character_of_the_signature_is_enough_to_refuse_a_token():
    encoded, signature = parts(make_session("pai", SECRET, NOW))
    flipped = ("0" if signature[0] != "0" else "1") + signature[1:]
    assert read_session(f"{encoded}.{flipped}", SECRET, NOW) is None
    assert read_session(f"{encoded}.{signature.upper()}", SECRET, NOW) is None   # even its case
    assert read_session(f"{encoded}.{signature[:-1]}", SECRET, NOW) is None      # or its length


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
def test_garbage_is_refused_without_raising(garbage):
    assert read_session(garbage, SECRET, NOW) is None


def test_a_correctly_signed_token_with_a_broken_body_is_refused_too():
    # Cannot happen with tokens made by make_session, but the signature is the only thing that
    # was checked up to here, so the reading must not trust the body because of it.
    for body in ("not base64 at all!", base64.urlsafe_b64encode(b"no separator").decode(),
                 base64.urlsafe_b64encode(b"pai|not-a-number").decode(),
                 base64.urlsafe_b64encode(b"\xff\xfe|1800000000").decode()):
        assert read_session(f"{body}.{sign(body)}", SECRET, NOW) is None


# --------------------------------------------------------------------------- renewing a session


def test_a_session_that_is_used_is_renewed_once_its_token_is_more_than_a_day_old():
    # The server then sends a new cookie, so a session ends only after 14 days without use.
    assert not needs_renewal(make_session("pai", SECRET, NOW - 3600), SECRET, NOW)
    assert not needs_renewal(make_session("pai", SECRET, NOW - DAY), SECRET, NOW)
    assert needs_renewal(make_session("pai", SECRET, NOW - DAY - 1), SECRET, NOW)
    assert needs_renewal(make_session("pai", SECRET, NOW - 13 * DAY), SECRET, NOW)


def test_only_a_good_token_is_renewed():
    expired = make_session("pai", SECRET, NOW - 15 * DAY)
    encoded, signature = parts(make_session("pai", SECRET, NOW - 2 * DAY))
    tampered = f"{encoded}.{'0' if signature[0] != '0' else '1'}{signature[1:]}"

    assert not needs_renewal(expired, SECRET, NOW)
    assert not needs_renewal(tampered, SECRET, NOW)
    assert not needs_renewal(make_session("pai", b"another secret, also 32 bytes!!!", NOW - 2 * DAY),
                             SECRET, NOW)
    assert not needs_renewal("garbage", SECRET, NOW)
