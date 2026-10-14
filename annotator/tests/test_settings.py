"""Tests for ``annotator.settings``: the environment, read and checked once.

``load_settings`` takes the environment as a plain dict, so none of these tests touches the real
one, and none needs a database. ``REQUIRED`` is the smallest environment that is accepted: the
three settings the user must give. Every test starts from it and changes one thing, so a failing
test points at the rule it checks. (One test reads ``.env.example``, the committed example of the
settings, where the repository root is there: it is not in the Docker image of the tests.)
"""

import re
from pathlib import Path

import pytest
from sqlalchemy.engine import make_url

from annotator.infrastructure.database import database_url
from annotator.settings import SettingsError, load_settings

REQUIRED = {"ANNOTATOR_PASSCODE": "1234", "ANNOTATOR_ADMIN_PASSCODE": "admin-pass",
            "POSTGRES_PASSWORD": "secret"}

# The three settings the user must give, which .env.example gives as placeholders.
SECRETS = ("ANNOTATOR_PASSCODE", "ANNOTATOR_ADMIN_PASSCODE", "POSTGRES_PASSWORD")

# The example of the settings, at the repository root (two folders above this one).
ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"


def problems_with(**changes: str) -> list[str]:
    """The lines of the ``SettingsError`` raised for ``REQUIRED`` with ``changes`` applied."""
    with pytest.raises(SettingsError) as error:
        load_settings({**REQUIRED, **changes})
    return str(error.value).splitlines()


def the_only_problem(**changes: str) -> str:
    """The one line of the ``SettingsError`` that ``changes`` provoke (it fails if there are more)."""
    lines = problems_with(**changes)
    assert len(lines) == 1, lines
    return lines[0]


def test_the_user_settings_and_the_defaults():
    s = load_settings(REQUIRED)
    assert (s.passcode, s.admin_passcode, s.db_password, s.public_url) == ("1234", "admin-pass", "secret", None)
    assert (s.db_host, s.db_port, s.db_name, s.db_user) == ("db", 5432, "annotator", "annotator")
    assert (s.data_root, s.exports_dir, s.backups_dir, s.cache_dir) == (
        Path("/app/data"), Path("/app/exports"), Path("/app/backups"), Path("/app/cache"))
    assert (s.host, s.port) == ("0.0.0.0", 8765)


def test_every_problem_is_named_in_one_message():
    with pytest.raises(SettingsError) as error:
        load_settings({})
    for name in ("ANNOTATOR_PASSCODE", "ANNOTATOR_ADMIN_PASSCODE", "POSTGRES_PASSWORD"):
        assert name in str(error.value)


def test_the_message_has_one_line_per_problem():
    lines = problems_with(ANNOTATOR_PASSCODE="  ", ANNOTATOR_PUBLIC_URL="ftp://x", ANNOTATOR_PORT="x")

    assert len(lines) == 3
    for name in ("ANNOTATOR_PASSCODE", "ANNOTATOR_PUBLIC_URL", "ANNOTATOR_PORT"):
        assert sum(name in line for line in lines) == 1, name


def test_the_internal_settings_can_be_overridden():
    # The image sets these; a program started outside Docker changes them the same way.
    s = load_settings({**REQUIRED,
                       "ANNOTATOR_DATA_ROOT": "/srv/data", "ANNOTATOR_EXPORTS_DIR": "/srv/exports",
                       "ANNOTATOR_BACKUPS_DIR": "/srv/backups", "ANNOTATOR_CACHE_DIR": "/srv/cache",
                       "ANNOTATOR_DB_HOST": "localhost", "ANNOTATOR_DB_PORT": "55432",
                       "ANNOTATOR_DB_NAME": "other", "ANNOTATOR_DB_USER": "someone",
                       "ANNOTATOR_HOST": "127.0.0.1", "ANNOTATOR_PORT": "9000"})

    assert (s.data_root, s.exports_dir, s.backups_dir, s.cache_dir) == (
        Path("/srv/data"), Path("/srv/exports"), Path("/srv/backups"), Path("/srv/cache"))
    assert (s.db_host, s.db_port, s.db_name, s.db_user) == ("localhost", 55432, "other", "someone")
    assert (s.host, s.port) == ("127.0.0.1", 9000)


def test_a_variable_set_to_nothing_counts_as_not_set():
    # Compose passes ANNOTATOR_PUBLIC_URL= (empty) when the user leaves it out of .env.
    s = load_settings({**REQUIRED, "ANNOTATOR_PUBLIC_URL": "", "ANNOTATOR_DB_HOST": "", "ANNOTATOR_PORT": ""})

    assert (s.public_url, s.db_host, s.port) == (None, "db", 8765)


def test_the_database_password_is_kept_exactly_as_written():
    # Unlike the passcodes it is not trimmed: spaces may be part of a password.
    assert load_settings({**REQUIRED, "POSTGRES_PASSWORD": " p w "}).db_password == " p w "


def test_the_admin_passcode_needs_8_characters_and_must_differ_from_the_experts():
    assert "ANNOTATOR_ADMIN_PASSCODE" in the_only_problem(ANNOTATOR_ADMIN_PASSCODE="1234567")
    assert "ANNOTATOR_ADMIN_PASSCODE" in the_only_problem(
        ANNOTATOR_PASSCODE="same-passcode", ANNOTATOR_ADMIN_PASSCODE="same-passcode")

    # Exactly 8 is enough.
    assert load_settings({**REQUIRED, "ANNOTATOR_ADMIN_PASSCODE": "12345678"}).admin_passcode == "12345678"


def test_the_admin_passcode_is_checked_after_trimming():
    # Padding with spaces must neither add length nor make two passcodes look different.
    assert "ANNOTATOR_ADMIN_PASSCODE" in the_only_problem(ANNOTATOR_ADMIN_PASSCODE=" 1234567 ")
    assert "ANNOTATOR_ADMIN_PASSCODE" in the_only_problem(
        ANNOTATOR_PASSCODE="same-passcode", ANNOTATOR_ADMIN_PASSCODE="  same-passcode ")


def test_passcodes_are_trimmed():
    s = load_settings({**REQUIRED, "ANNOTATOR_PASSCODE": " 1234 ", "ANNOTATOR_ADMIN_PASSCODE": "\tadmin-pass\n"})
    assert (s.passcode, s.admin_passcode) == ("1234", "admin-pass")

    assert "ANNOTATOR_PASSCODE" in the_only_problem(ANNOTATOR_PASSCODE="   ")


# --------------------------------------------------------------------------- the placeholders of .env.example (R36)
#
# .env.example is committed, so its values are public, and port 8765 is open to the Wi-Fi and the tailnet: a server
# started with them would let anybody who reads the repository in as the expert, or as the admin, who can download the
# exports of masks derived from patients. Its values all start with "change-me", and a value that still does is refused.


@pytest.mark.parametrize("name, placeholder", [
    ("ANNOTATOR_PASSCODE", "change-me-expert"),
    ("ANNOTATOR_ADMIN_PASSCODE", "change-me-admin"),
    ("POSTGRES_PASSWORD", "change-me-database"),
])
def test_a_placeholder_of_the_example_is_refused(name, placeholder):
    line = the_only_problem(**{name: placeholder})

    assert line.startswith(f"{name} ") and "change-me" in line and ".env" in line     # which one, why, and where
    assert placeholder not in line                                                    # never the value itself


@pytest.mark.parametrize("given", ["change-me", "CHANGE-ME-expert", "Change-Me-Please", "  change-me-admin  "])
@pytest.mark.parametrize("name", SECRETS)
def test_a_placeholder_is_refused_whatever_its_case_and_the_blanks_around_it(name, given):
    assert the_only_problem(**{name: given}).startswith(f"{name} ")


@pytest.mark.parametrize("given", ["my-change-me", "not-change-me-at-all", "x change-me", "1234-change-me"])
@pytest.mark.parametrize("name", SECRETS)
def test_a_value_with_change_me_further_on_is_accepted(name, given):
    load_settings({**REQUIRED, name: given})          # no SettingsError: only a value that *starts* with it is refused


@pytest.mark.parametrize("passcode, admin_passcode, password", [
    ("test-only", "test-only-admin", "test-only"),        # Compose's throwaway values, in the README and compose.yaml
    ("1234", "admin-pass", "secret"),                      # the tests'
])
def test_the_throwaway_values_of_the_tests_and_the_documents_are_still_accepted(passcode, admin_passcode, password):
    s = load_settings({"ANNOTATOR_PASSCODE": passcode, "ANNOTATOR_ADMIN_PASSCODE": admin_passcode,
                       "POSTGRES_PASSWORD": password})
    assert (s.passcode, s.admin_passcode, s.db_password) == (passcode, admin_passcode, password)


def test_a_env_copied_from_the_example_and_not_filled_in_is_refused():
    if not ENV_EXAMPLE.is_file():
        pytest.skip("the repository root, with .env.example, is not in the Docker image of the tests")
    # The lines that set a value (the optional settings are commented out), exactly as Compose would read them.
    example = dict(re.findall(r"^([A-Z_]+)=(.*)$", ENV_EXAMPLE.read_text(encoding="utf-8"), flags=re.MULTILINE))
    assert set(example) == set(SECRETS)
    assert all(value.startswith("change-me") for value in example.values())

    with pytest.raises(SettingsError) as error:
        load_settings(example)

    lines = str(error.value).splitlines()
    assert len(lines) == 3 and all("change-me" in line for line in lines)                 # one line for each of them
    assert [line.split()[0] for line in lines] == ["ANNOTATOR_PASSCODE", "ANNOTATOR_ADMIN_PASSCODE",
                                                    "POSTGRES_PASSWORD"]


def test_the_public_url_is_optional_and_http_or_https():
    assert load_settings({**REQUIRED, "ANNOTATOR_PUBLIC_URL": ""}).public_url is None
    assert "ANNOTATOR_PUBLIC_URL" in the_only_problem(ANNOTATOR_PUBLIC_URL="ftp://x")
    s = load_settings({**REQUIRED, "ANNOTATOR_PUBLIC_URL": "https://mac.tailnet.ts.net"})
    assert s.public_url == "https://mac.tailnet.ts.net"


@pytest.mark.parametrize("given, expected", [
    ("   ", None),
    ("http://192.168.0.10:8765", "http://192.168.0.10:8765"),
    ("  http://192.168.0.10:8765 ", "http://192.168.0.10:8765"),
])
def test_other_forms_of_a_public_url_that_are_accepted(given, expected):
    assert load_settings({**REQUIRED, "ANNOTATOR_PUBLIC_URL": given}).public_url == expected


@pytest.mark.parametrize("given", [
    "mac.tailnet.ts.net", "http://", "http://host:abc", "javascript:alert(1)"])
def test_a_public_url_that_is_not_an_http_address_is_refused(given):
    assert "ANNOTATOR_PUBLIC_URL" in the_only_problem(ANNOTATOR_PUBLIC_URL=given)


@pytest.mark.parametrize("name", ["ANNOTATOR_DB_PORT", "ANNOTATOR_PORT"])
@pytest.mark.parametrize("given", ["x", "0", "65536", "-1", "80.5", "1_000", "8 0"])
def test_a_port_must_be_a_number_between_1_and_65535(name, given):
    assert name in the_only_problem(**{name: given})


def test_the_ends_of_the_port_range_are_accepted():
    s = load_settings({**REQUIRED, "ANNOTATOR_DB_PORT": "1", "ANNOTATOR_PORT": "65535"})

    assert (s.db_port, s.port) == (1, 65535)


def test_the_passcodes_and_the_password_stay_out_of_the_repr():
    # Anything that prints the settings (a log line, a traceback) must not print the secrets.
    s = load_settings({"ANNOTATOR_PASSCODE": "expert-code-9", "ANNOTATOR_ADMIN_PASSCODE": "admin-code-9",
                       "POSTGRES_PASSWORD": "database-code-9"})

    shown = repr(s)

    assert "code-9" not in shown
    assert "db_host='db'" in shown       # the rest is still there, so the repr is useful


def test_the_database_url_points_at_the_settings():
    s = load_settings({**REQUIRED, "ANNOTATOR_DB_HOST": "localhost", "ANNOTATOR_DB_PORT": "55432",
                       "ANNOTATOR_DB_NAME": "other", "ANNOTATOR_DB_USER": "someone"})

    url = database_url(s)

    assert url.drivername == "postgresql+psycopg"
    assert (url.host, url.port, url.database, url.username, url.password) == (
        "localhost", 55432, "other", "someone", "secret")


def test_the_database_url_works_with_any_password():
    s = load_settings({**REQUIRED, "POSTGRES_PASSWORD": "p@ss/w:rd#"})

    text = database_url(s).render_as_string(hide_password=False)

    assert make_url(text).password == "p@ss/w:rd#"
