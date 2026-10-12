# The annotator's image, built in two stages from the same base.
#
#   runtime  what runs the server: Python, the annotator, and the PostgreSQL client tools
#            (pg_dump and pg_restore, for backups). This is what the stack uses.
#   test     the runtime stage plus pytest and Node.js. It runs the whole test suite and is
#            never used to serve anyone.
#
# Always name the stage you want (`target:` in compose.yaml): a build without a target builds
# the last stage of the file, which is `test`.
#
# The build context is the folder of this file (annotator/), so every path below is relative to it.

FROM python:3.12-slim AS runtime

# pg_dump has to be of the same major version as the server it dumps, and Debian's own
# postgresql-client is older than the server image (postgres:18). So the client comes from the
# PostgreSQL project's apt repository, for this Debian release (${VERSION_CODENAME}, read from
# /etc/os-release). curl is only needed to fetch the repository's signing key, and goes again.
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates curl; \
    . /etc/os-release; \
    install -d /usr/share/postgresql-common/pgdg; \
    curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc \
        https://www.postgresql.org/media/keys/ACCC4CF8.asc; \
    echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt ${VERSION_CODENAME}-pgdg main" \
        > /etc/apt/sources.list.d/pgdg.list; \
    apt-get update; \
    apt-get install -y --no-install-recommends postgresql-client-18; \
    apt-get purge -y --auto-remove curl; \
    rm -rf /var/lib/apt/lists/*

# The server does not need to be root. UID 1000 is the first ordinary user on most Linux
# machines, so the files it writes into the folders shared with the host (exports, backups)
# belong to the person who runs the stack.
RUN useradd --uid 1000 annotator

WORKDIR /app

# The folders the settings name (annotator/settings.py). /app/data is shared from the host
# read-only, so it is left alone. The others belong to the server; /app/cache is also a
# named volume, which takes its owner from this folder when it is first created.
RUN mkdir -p /app/data /app/exports /app/backups /app/cache \
    && chown annotator /app/exports /app/backups /app/cache

COPY pyproject.toml README.md ./
COPY annotator/ annotator/
COPY web/ web/

# Editable (-e) on purpose: the package stays where it was copied, so web/ is found next to it
# (the server looks for the web page in ../web, relative to the package).
RUN pip install --no-cache-dir -e .

# The internal settings of annotator/settings.py. The user's own settings (passcodes, database
# password, public address) are given at run time, from .env. PYTHONUNBUFFERED makes what the
# program prints, the start-up banner above all, reach `docker compose logs` at once instead of
# waiting in a buffer.
ENV ANNOTATOR_DATA_ROOT=/app/data \
    ANNOTATOR_EXPORTS_DIR=/app/exports \
    ANNOTATOR_BACKUPS_DIR=/app/backups \
    ANNOTATOR_CACHE_DIR=/app/cache \
    ANNOTATOR_DB_HOST=db \
    ANNOTATOR_DB_PORT=5432 \
    ANNOTATOR_DB_NAME=annotator \
    ANNOTATOR_DB_USER=annotator \
    PYTHONUNBUFFERED=1

USER annotator
EXPOSE 8765
ENTRYPOINT ["python", "-m", "annotator"]
CMD ["serve"]


FROM runtime AS test

USER root

# Node.js runs the tests of the web client (`node --test`). The binary is one self-contained
# program, so it is enough to copy it from the official image.
COPY --from=node:22-slim /usr/local/bin/node /usr/local/bin/node

RUN pip install --no-cache-dir -e ".[dev]"

COPY --chown=annotator tests/ tests/
COPY --chown=annotator docs/ docs/
COPY --chown=annotator scripts/ scripts/

# pytest keeps a cache folder in the directory it runs from, so the user who runs the tests has
# to be able to write there.
RUN chown annotator /app

USER annotator

# The runtime stage's entry point starts the server; this stage runs the tests instead.
ENTRYPOINT []
CMD ["sh", "-c", "pytest -q && node --test tests/js/"]
