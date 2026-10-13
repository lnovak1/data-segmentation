#!/bin/sh
# smoke_test.sh: bring a whole throwaway annotator stack up, use it the way the two people do, and take it down.
#
# What it checks
# --------------
# The unit and integration tests prove the parts, each on its own. This script proves that the parts work together
# once Docker has put them together, the way a person starts them:
#
#   1. the practice dataset is written, and the stack is built and started from nothing (the database, the server,
#      the folders shared with the Mac, the port);
#   2. the admin logs in and makes the project `dev` from the practice images, boxes and queue;
#   3. the expert logs in, opens the image `img_c`, makes the label `Carie`, saves a 10 x 10 mask inside the box
#      `img_c_b00`, and marks the image done;
#   4. the admin exports the project, and the file is loaded with pycocotools, inside the server's container, which
#      is how the training study will read it;
#   5. the admin backs the database up, and the backup is a file `pg_restore` can read;
#   6. the stack is taken down, and nothing of it is left behind.
#
# It uses curl, as the two web pages use fetch: it calls the API, and nothing else. It exits with status 0 only if
# every step passed, and with another status, after printing what went wrong, at the first step that failed.
#
# How it keeps away from the real stack
# -------------------------------------
# It runs next to the real stack (the expert's, with his database) and must never touch it. Four things see to that:
#
#   * Its own Compose project: every Docker command below says `-p annotator-smoke`. Compose names the containers,
#     the network and the volumes after the project (annotator-smoke_pgdata...), so the smoke stack and the real
#     one cannot meet. The tests (tests/test_docs.py) check that every Compose command of this file says it.
#   * Its own settings: `--env-file "$WORK/.env"` points every command at a file this script writes inside a
#     temporary folder. Compose insists on POSTGRES_PASSWORD, ANNOTATOR_PASSCODE and ANNOTATOR_ADMIN_PASSCODE for
#     every command, even `down`, and the file gives them (throwaway values, used by nothing else). The repository's
#     own `.env`, the real settings, is neither read nor written. A setting in the shell's environment would beat
#     the file, so the settings are unset first.
#   * Its own folders and port: the data, exports and backups folders are inside the temporary folder, and the
#     server answers on port 18765, so nothing is written next to the real data and the real port 8765 is left alone.
#   * A trap tears everything down however the script ends: success, a failed step, or Ctrl+C. The command is
#     `docker compose -p annotator-smoke down -v`. The -v removes the volumes, which is right here (the database of
#     the smoke test is a throwaway) and would be a disaster anywhere else: without `-p annotator-smoke` the same
#     command deletes the real database. That is why the project name is spelled out on the line.
#
# How to run it
# -------------
# From the repository root, with Docker Desktop running and the virtual environment made (README, "Setup"):
#
#     sh annotator/scripts/smoke_test.sh
#
# If `docker` is not on the PATH, name it: DOCKER=~/.docker/bin/docker sh annotator/scripts/smoke_test.sh
# The first run builds the image and takes a few minutes; the next ones use Docker's cache. The image
# (annotator-smoke-annotator) stays after the run, for that reason; `docker image rm annotator-smoke-annotator`
# removes it. If a run was killed (not interrupted: killed) and left its stack behind, the next run starts by
# removing it.
#
# Afterwards `docker volume ls` shows no volume of annotator-smoke, and the script itself checks that.

set -eu

DOCKER=${DOCKER:-docker}

# The repository root: this file is annotator/scripts/smoke_test.sh. It is worked out from the place of the file,
# so the script does the same wherever it is started from. Compose is run from the root (compose.yaml is there).
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"

# The virtual environment's Python writes the practice dataset (annotator.devdata needs numpy and Pillow), makes the
# mask picture and reads the JSON answers.
PYTHON=${PYTHON:-$ROOT/annotator/.venv/bin/python}

# Settings of the real stack that may be in the shell's environment. Compose gives the environment priority over an
# env file, so left alone they would replace the throwaway values below (and point the smoke stack at the real
# folders). COMPOSE_* variables could change the project, the file or the profiles.
unset POSTGRES_PASSWORD ANNOTATOR_PASSCODE ANNOTATOR_ADMIN_PASSCODE ANNOTATOR_PUBLIC_URL \
      ANNOTATOR_DATA_HOST_DIR ANNOTATOR_EXPORTS_HOST_DIR ANNOTATOR_BACKUPS_HOST_DIR ANNOTATOR_HOST_PORT \
      COMPOSE_PROJECT_NAME COMPOSE_FILE COMPOSE_PROFILES COMPOSE_ENV_FILES

# Throwaway values. The passcodes follow the rules of the real ones: the admin's has at least 8 characters and
# differs from the expert's.
PORT=18765
BASE=http://localhost:$PORT
DB_PASSWORD=smoke-database-password
EXPERT_PASSCODE=smoke-expert-passcode
ADMIN_PASSCODE=smoke-admin-passcode

# --------------------------------------------------------------------------- what can be checked before anything starts

if [ ! -x "$PYTHON" ]; then
    echo "smoke test: $PYTHON is missing. Make the virtual environment first (README, 'Setup')." >&2
    exit 1
fi
if ! "$DOCKER" info > /dev/null 2>&1; then
    echo "smoke test: Docker does not answer. Start Docker Desktop; if 'docker' is not on the PATH, run" >&2
    echo "  DOCKER=~/.docker/bin/docker sh annotator/scripts/smoke_test.sh" >&2
    exit 1
fi

# --------------------------------------------------------------------------- the temporary folder, and the trap

# Everything the script writes is in here: the settings, the folders the server shares with the Mac, the cookies.
# `mktemp -d` makes a folder with a name nobody else has, in the system's place for temporary files.
WORK=$(mktemp -d)

# Runs when the script ends, however it ends. `$?` is the status the script is ending with, and it is kept: a
# cleanup must not turn a failure into a success.
cleanup() {
    status=$?
    trap - EXIT INT TERM HUP       # a second Ctrl+C must not start the cleanup again
    set +e                         # whatever fails here, the rest of the cleanup still runs
    # Without the env file Compose cannot read compose.yaml (it needs the three settings), so there is nothing to
    # take down: the script ended before it started anything.
    if [ -f "$WORK/.env" ]; then
        if [ "$status" -ne 0 ]; then
            echo "smoke test: FAILED (status $status). The end of the log of the smoke stack:" >&2
            "$DOCKER" compose -p annotator-smoke --env-file "$WORK/.env" logs --no-color --tail 60 >&2
        fi
        # -v is safe here, and only here: it removes the volumes of the project annotator-smoke, the throwaway database.
        "$DOCKER" compose -p annotator-smoke --env-file "$WORK/.env" down -v >&2
        if [ $? -ne 0 ]; then
            echo "smoke test: the smoke stack could not be taken down. Remove what is left with:" >&2
            echo "  POSTGRES_PASSWORD=x ANNOTATOR_PASSCODE=x ANNOTATOR_ADMIN_PASSCODE=xxxxxxxx docker compose -p annotator-smoke down -v" >&2
            [ "$status" -eq 0 ] && status=1
        elif [ -n "$("$DOCKER" volume ls --quiet --filter label=com.docker.compose.project=annotator-smoke)" ]; then
            echo "smoke test: a volume of the project annotator-smoke is left after the teardown." >&2
            [ "$status" -eq 0 ] && status=1
        fi
    fi
    rm -rf "$WORK"
    # Said last, after the teardown: "PASSED" means the steps went well and nothing of the stack is left.
    [ "$status" -eq 0 ] && echo "smoke test: PASSED"
    exit "$status"
}
trap cleanup EXIT
# A signal ends a shell without running its EXIT trap unless the signal is turned into an exit: Ctrl+C is INT, `kill`
# is TERM, closing the terminal is HUP. (The statuses are the usual 128 + the signal's number.)
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

# --------------------------------------------------------------------------- helpers

step() {
    printf '\n==> %s\n' "$*"
}

fail() {
    echo "smoke test: $*" >&2
    exit 1
}

# send JAR STATUS METHOD PATH [curl arguments...]
#   One request to the smoke stack. JAR is the file that keeps the cookies of one person (curl reads it and writes it
#   back, as a browser keeps its cookies); STATUS is the answer the step needs, and any other one stops the script
#   after showing what the server said. The answer's body is left in $WORK/answer.
send() {
    jar=$1
    expected=$2
    method=$3
    path=$4
    shift 4
    got=$(curl --silent --show-error --max-time 60 --request "$method" \
               --cookie "$jar" --cookie-jar "$jar" \
               --output "$WORK/answer" --write-out '%{http_code}' \
               "$@" "$BASE$path")
    if [ "$got" != "$expected" ]; then
        echo "smoke test: $method $path answered $got, not $expected:" >&2
        cat "$WORK/answer" >&2
        echo >&2
        exit 1
    fi
}

# send_json JAR STATUS METHOD PATH JSON
#   The same, with a JSON body. The admin API refuses a write that does not say Content-Type: application/json (415),
#   so every body goes with that header, and a request with nothing to say sends {}. The body goes through a file,
#   not through the command line: a passcode on a command line can be seen by anyone who lists the processes.
send_json() {
    printf '%s' "$5" > "$WORK/body.json"
    send "$1" "$2" "$3" "$4" --header 'Content-Type: application/json' --data-binary @"$WORK/body.json"
}

# field NAME: the value of the key NAME in the JSON object of the last answer.
field() {
    "$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$WORK/answer" "$1"
}

# expect NAME VALUE: the key NAME of the last answer must have the value VALUE.
expect() {
    found=$(field "$1")
    [ "$found" = "$2" ] || fail "the answer has $1 = $found, and it should be $2"
}

# --------------------------------------------------------------------------- the stack

JAR_ADMIN=$WORK/admin.cookies
JAR_EXPERT=$WORK/expert.cookies

step "writing the practice dataset: three small pictures, a box on one of them, and a queue"
mkdir "$WORK/data" "$WORK/exports" "$WORK/backups"
"$PYTHON" "$ROOT/annotator/scripts/make_dev_project.py" --data "$WORK/data" --data-only
# The server runs as another user inside its container (UID 1000), and on a Linux host it can read and write only
# what that user may: the dataset must be readable, and the two folders it writes into must be writable, by anyone.
# (They are in a throwaway folder; on a Mac with Docker Desktop this changes nothing.)
chmod -R a+rX "$WORK/data"
chmod 777 "$WORK/exports" "$WORK/backups"

step "writing the settings of the smoke stack (throwaway values, in the temporary folder)"
# The paths are in single quotes: Compose reads an env file itself, and would drop what follows a $ or a ' #'.
cat > "$WORK/.env" <<EOF
POSTGRES_PASSWORD=$DB_PASSWORD
ANNOTATOR_PASSCODE=$EXPERT_PASSCODE
ANNOTATOR_ADMIN_PASSCODE=$ADMIN_PASSCODE
ANNOTATOR_HOST_PORT=$PORT
ANNOTATOR_DATA_HOST_DIR='$WORK/data'
ANNOTATOR_EXPORTS_HOST_DIR='$WORK/exports'
ANNOTATOR_BACKUPS_HOST_DIR='$WORK/backups'
EOF

step "removing what an earlier run that was killed may have left (this project only; 'No resource found' means nothing)"
"$DOCKER" compose -p annotator-smoke --env-file "$WORK/.env" down -v

step "building the image and starting the stack from scratch (--wait: until the server answers its health check)"
# The first build takes a few minutes. --wait-timeout keeps a server that never gets well from holding the script up.
"$DOCKER" compose -p annotator-smoke --env-file "$WORK/.env" up -d --build --wait --wait-timeout 300

step "the server's health check, from the Mac (it needs no login)"
send "$WORK/anonymous.cookies" 200 GET /api/health

# --------------------------------------------------------------------------- the admin

step "admin: logging in, and making the project dev from the practice dataset"
send_json "$JAR_ADMIN" 200 POST /api/admin/login "{\"passcode\": \"$ADMIN_PASSCODE\"}"
send_json "$JAR_ADMIN" 201 POST /api/admin/projects \
    '{"name": "dev", "images_dir": "dev/images", "boxes_file": "dev/boxes.json", "queue_file": "dev/splits.json"}'
expect name dev
expect images_total 3
expect boxes_total 3

# --------------------------------------------------------------------------- the expert

step "expert: logging in (and checking that the expert's cookie does not open the admin's API)"
send_json "$JAR_EXPERT" 200 POST /api/login "{\"passcode\": \"$EXPERT_PASSCODE\", \"annotator\": \"smoke\"}"
send "$JAR_EXPERT" 401 GET /api/admin/projects

step "expert: opening img_c and making the label Carie"
send "$JAR_EXPERT" 200 POST /api/projects/dev/images/img_c/open
# The accent is written as a JSON escape (á), so that the script does not depend on the terminal's encoding.
send_json "$JAR_EXPERT" 200 POST /api/projects/dev/labels '{"name": "Cárie"}'
LABEL_ID=$(field label_id)

step "expert: saving a 10 x 10 mask inside the box img_c_b00, which covers the pixels 10 to 39"
# The picture the iPad's canvas exports: opaque where the expert drew, transparent elsewhere. This one is wholly
# drawn. The image is 300 x 200 and is shown as it is (scale 1), so the offset of the crop is a pixel of the picture.
"$PYTHON" -c 'import sys; from PIL import Image; Image.new("RGBA", (10, 10), (255, 255, 255, 255)).save(sys.argv[1])' \
    "$WORK/mask.png"
# --form-string: the text goes as it is, with no special meaning for an @ or a ; in it.
send "$JAR_EXPERT" 200 POST /api/projects/dev/images/img_c/annotations \
    --form "mask=@$WORK/mask.png;type=image/png" \
    --form-string "meta={\"client_uuid\": \"7b1f1a6e-2d3c-4a5b-8c9d-0e1f2a3b4c5d\", \"offset_x\": 15, \"offset_y\": 15, \"label_id\": $LABEL_ID}"
expect area 100
expect source box          # it lies in the box, so it was linked to it by itself

step "expert: marking the image done (allowed because its only box now has an annotation)"
send "$JAR_EXPERT" 200 POST /api/projects/dev/images/img_c/done
expect status done

# --------------------------------------------------------------------------- the export

step "admin: exporting the project (the images that are done)"
send_json "$JAR_ADMIN" 200 POST /api/admin/projects/dev/exports '{}'
EXPORT_FILE=$(field file)
expect images 1
expect annotations 1
[ -s "$WORK/exports/dev/$EXPORT_FILE" ] || fail "the export $EXPORT_FILE is not in the exports folder of the Mac"

step "loading the export with pycocotools, inside the server's container, as the training study will"
# -T: no terminal is attached, since the script's input is the Python text below. The file is read by the program
# that the training study uses, and its content is checked against what the steps above did.
"$DOCKER" compose -p annotator-smoke --env-file "$WORK/.env" exec -T annotator python - "$EXPORT_FILE" <<'PYTHON'
import sys

from pycocotools.coco import COCO

coco = COCO("/app/exports/dev/" + sys.argv[1])        # raises if the file is missing or is not a COCO file
(image,) = coco.dataset["images"]                      # exactly one: img_c, the only image that is done
(annotation,) = coco.dataset["annotations"]
assert image["file_name"] == "img_c.jpg" and image["status"] == "done", image
assert [box["box_id"] for box in image["reference_boxes"]] == ["img_c_b00"], image["reference_boxes"]
assert annotation["image_id"] == image["id"], annotation
assert annotation["attributes"]["linked_boxes"] == ["img_c_b00"], annotation["attributes"]
assert annotation["bbox"] == [15, 15, 10, 10], annotation["bbox"]
assert annotation["area"] == 100, annotation["area"]
assert int(coco.annToMask(annotation).sum()) == 100       # the mask, decoded, has exactly the pixels that were drawn
assert [category["name"] for category in coco.dataset["categories"]] == ["Cárie"], coco.dataset["categories"]
print("the export loads with pycocotools: one image, one annotation, a mask of 100 pixels")
PYTHON

# --------------------------------------------------------------------------- the backup

step "admin: backing the database up"
send_json "$JAR_ADMIN" 200 POST /api/admin/backups '{}'
BACKUP_FILE=$(field file)
expect kind manual
[ -s "$WORK/backups/$BACKUP_FILE" ] || fail "the backup $BACKUP_FILE is not in the backups folder of the Mac"

step "reading the backup with pg_restore, inside the server's container (a backup nobody can read is no backup)"
"$DOCKER" compose -p annotator-smoke --env-file "$WORK/.env" exec -T annotator pg_restore --list "/app/backups/$BACKUP_FILE" > /dev/null

# --------------------------------------------------------------------------- the end

# Falling off the end of the script runs the trap: the stack comes down, the temporary folder goes, and the status
# stays 0 if the teardown went well.
step "every step passed; taking the smoke stack down"
