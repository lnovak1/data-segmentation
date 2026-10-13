# iPad annotator

A small web app for drawing labelled masks on images with an iPad and an Apple Pencil. A server
runs on the Mac, in Docker, the iPad opens it in Safari, and the expert traces lesions (or anything
else) and gives each one a label. Images never leave your own machine or network: the page loads
nothing from the internet. Nor are they stored on the iPad: every answer of the server's API says
`Cache-Control: no-store`, so Safari keeps no copy of an X-ray or of a saved mask. (The page's own
files are kept, and checked for a newer version each time; a drawing that is not saved yet is kept
on the iPad until it is, so that a reload does not lose it.)

This folder is a self-contained sub-project: it has its own `pyproject.toml`, virtual
environment and tests, and it never imports anything from `training/`. The two meet only through
files on disk (the COCO export).

- For the expert (Portuguese first, then English): [docs/guia_especialista.md](docs/guia_especialista.md).
  It is Markdown with pictures: open it in any Markdown viewer and print it or save it as a PDF
  for him.
- To run on the real iPad before the expert starts: [docs/ipad_checklist.md](docs/ipad_checklist.md)

All commands below are run from the repository root.

## Setup

The annotator runs in Docker: one container for the server and one for its PostgreSQL database,
both described in `compose.yaml` at the repository root. To run it, the Mac needs
[Docker Desktop](https://www.docker.com/products/docker-desktop/), running, and nothing else.

For the tests and the development scripts, make the sub-project's virtual environment once:

```bash
python3 -m venv annotator/.venv
annotator/.venv/bin/pip install -e "annotator[dev]"
```

Python 3.12 or newer is required. (`[dev]` adds the test tools.)

## Start

1. **Settings.** Copy `.env.example` to `.env`, in the repository root, and fill it in:

   ```bash
   cp .env.example .env
   ```

   - `POSTGRES_PASSWORD`: the password of the database user. Any text; nobody types it. Set it
     before the first start: the database is made with it, and keeps it.
   - `ANNOTATOR_PASSCODE`: the expert's passcode, typed on the iPad. Six digits or more, so that
     guessing it takes days.
   - `ANNOTATOR_ADMIN_PASSCODE`: the admin's passcode, for the admin screen. At least 8
     characters, and not the expert's.
   - `ANNOTATOR_PUBLIC_URL`: the address the iPad uses, such as `http://192.168.0.10:8765` (the
     Mac's address on the Wi-Fi, in System Settings > Wi-Fi > Details, with `:8765`), or the
     Tailscale one (see "Open it on the iPad"). Optional, but without it the banner has no QR code.

   A value with blanks, `#` or `$` in it goes in single quotes: `ANNOTATOR_PASSCODE='my passcode'`.
   `.env` is never committed. Compose refuses to start without the first three, and names the one
   that is missing. The server checks the passcodes when it starts: if one breaks a rule, it stops
   with a one-line message in its log (step 3), and Docker keeps trying again until `.env` is
   fixed and `docker compose up -d` is run again.

2. **Start the stack:**

   ```bash
   docker compose up -d
   ```

   The first time, this builds the annotator's image and makes the database, which takes a few
   minutes. From then on the stack keeps running, and starts again by itself whenever Docker
   Desktop does, until `docker compose stop`.

3. **Read the banner**, which has the iPad's address and its QR code:

   ```bash
   docker compose logs annotator
   ```

   ```
   iPad annotator is running.

     On the iPad, open:
         http://192.168.0.10:8765
     or point the iPad's camera at this:

       <QR code>

     Admin screen, on this computer:
         http://localhost:8765/admin/

     Projects:
         CariesXrays   3000 images (812 done), 4120 boxes (1203 resolved)

     To stop it: docker compose stop
   ```

   (Docker puts `annotator-1  |` in front of every line.) The passcodes are never printed.

4. **Create the real project**, once: open `http://localhost:8765/admin/` on the Mac, log in with
   the admin passcode, and make a new project with these settings:

   | Setting | Value |
   |---|---|
   | Name | `CariesXrays` |
   | Images folder | `cariesxrays/images` |
   | Boxes file | `cariesxrays/boxes.json` |
   | Queue file | `cariesxrays/splits.json` |
   | Queue order | `test_expert_priority, test, val, train` |

   The paths are inside `data/`, the folder at the repository root that the data-preparation
   plan fills; the server reads it and never writes to it. The form offers them in dropdowns.
   **Check** shows what the project would be (how many images and boxes, the groups of the queue,
   and every problem it finds), and **Create** makes it, once a check has found no problem. The
   queue order starts as the queue file lists its groups: put them in the order above with the
   ▲ and ▼ buttons, and check again. The queue begins with the 250 `test_expert_priority` images.

5. **On the iPad**, open the public address: point the camera at the QR code of the banner and tap
   the banner it shows, or type the address in Safari. Enter a name and the expert's passcode.
   The name is remembered.

Good to know:

- **After the switch from the first version of the annotator, the iPad asks for the passcode once
  more.** A login now says whether it is the expert's or the admin's, and the first version's
  logins did not, so they are not accepted any more.
- **The login lasts while it is used.** The iPad stays signed in through restarts of the server
  and of the Mac: the login is a signed cookie, good for 14 days, and the server renews it once a
  day while the app is used. So the passcode is asked again only after 14 days in which the app
  was not opened at all. The key that signs the cookies is kept in the database. The admin's
  login lasts 12 hours.
- **Guessing a passcode is slow on purpose.** Login attempts from all devices wait in one line,
  one attempt per second, and a wrong passcode is answered a second later. With more than ten
  attempts waiting, the app says "Aguarde um momento e tente novamente." (wait a moment and try
  again). The right passcode, with nobody else in line, is answered at once.
- **The admin screen** (`http://localhost:8765/admin/`, in Portuguese or English: the PT / EN
  buttons) lists the projects with their numbers. Each project has its buttons on the list:
  **Settings**, **Refresh**, **Export**, **Archive** (or **Unarchive**) and **Delete**. Settings
  opens the project's own screen, where its queue order is changed (it takes effect at once) and
  where the same Refresh, Export, Archive and Delete are. Delete is offered only while the project
  has no annotation and no decision on a box (and asks first): archive a project that has, and the
  expert no longer sees it. Export is described in "Exporting a training set". The sentences of the
  problems and warnings of a check or a refresh come from the server, in English.
- **New pictures in a project's folder** are seen after **Refresh**, on the admin screen.
- **Keep the Mac awake** and plugged in while the expert works: if it sleeps, saves fail with "Sem
  conexão com o servidor". `caffeinate -i`, left running in a Terminal window, keeps it awake
  until Ctrl+C.
- **To stop the annotator:** `docker compose stop`; `docker compose up -d` starts it again. Never
  add `-v` to `docker compose down`: it deletes the database (see "Backups").

## Before the expert starts

1. **Agree the lesion boundary** with the expert: what exactly counts as the edge of a caries
   lesion. Write the agreed definition into the guide (`docs/guia_especialista.md`, section
   "Borda da lesão" and its English twin) and into the app's instructions screen (the key
   `instructions.boundary`, Portuguese and English, in `annotator/web/js/i18n.js`). Until then
   both say "(definição da borda da lesão: a definir com o especialista)".
2. **Create the real project** ("Start", step 4) and give the expert his passcode
   (`ANNOTATOR_PASSCODE` in `.env`).
3. **Run the iPad checklist** (`docs/ipad_checklist.md`) on the real iPad, on the real project,
   with the 10-lesion timing trial, and fix whatever fails. It needs the real project: items 10,
   11 and 22 and the timing trial are about real X-rays.

## Open it on the iPad

- **Same Wi-Fi:** the address is the Mac's on the Wi-Fi, with the port:
  `http://<the Mac's address>:8765`. Put it in `.env` as `ANNOTATOR_PUBLIC_URL` and the banner
  shows it with a QR code: point the iPad's camera at it and tap the banner it shows. Enter a name
  and the passcode. The name is remembered.
- **Tailscale** (also away from home): install Tailscale on the Mac and the iPad, signed in to the
  same account. The Mac's Tailscale address (100.x.y.z) is in the Tailscale menu, and
  `http://<that address>:8765` works the same. Make it `ANNOTATOR_PUBLIC_URL` if it is the one the
  iPad uses.

After a change to `.env`, `docker compose up -d` starts the server again with it.

Use the same address every time. The iPad keeps the login, the image settings and unfinished
drawings **per web address**, and the Home Screen icon remembers the address it was added from.
A Wi-Fi address can change when the router restarts; the Tailscale one does not.

On the image screen the page itself never zooms: a pinch zooms the picture only, and a pinch or a
double tap on the toolbar or the list of annotations does nothing to the page. So the toolbar
keeps its size and **Concluir** and **Salvar** stay on the screen, which matters in the Home
Screen app: it has no reload button to undo a zoom. (Item 6 of the checklist tries it on the iPad.)

If the iPad cannot connect:

- Is it on the same Wi-Fi as the Mac, and not on a guest network? (Some networks stop devices
  from talking to each other; use Tailscale then.)
- Is the Mac awake, with Docker Desktop running? `docker compose ps` lists the annotator, as
  `healthy` when it works. Is the address the one the banner shows?
- If macOS asked whether Docker may accept incoming connections, the answer must be Allow.
- If `docker compose up -d` says that port 8765 is already allocated, another program uses it:
  often the first version of the annotator, still running in a Terminal window. Stop it there
  with Ctrl+C, and start the stack again.

## Add to Home Screen

In Safari on the iPad: tap the Share button, then **Add to Home Screen**, then **Add**. The icon
(a white tooth on blue, named "Anotador") opens the annotator full-screen, with no Safari bars.
Do this from the address you will keep using. The Home Screen app may ask for the name and the
passcode once: it can keep its own login.

### Optional: HTTPS over Tailscale

```bash
tailscale serve --bg 8765
```

This gives the Mac a secure `https://<mac-name>.<tailnet>.ts.net` address on your Tailscale
network (the first time, Tailscale says how to turn on HTTPS for the network). Open it on the iPad
and add *that* address to the Home Screen: full-screen mode is most reliable over HTTPS. Make it
`ANNOTATOR_PUBLIC_URL` in `.env`, so that the banner shows it. `tailscale serve status` shows what
is served and `tailscale serve reset` switches it off.

## Commands

The server is the stack's main command: the image runs `python -m annotator serve` by itself
("Start", step 2). The other commands run inside the server's container, while it runs:

```bash
docker compose exec annotator python -m annotator export CariesXrays
docker compose exec annotator python -m annotator backup
```

`restore` needs the server stopped, so it runs in a fresh container of its own (the file is the
backup to put back):

```bash
docker compose stop annotator
docker compose run --rm annotator restore backups/manual-20261012-181500Z.dump
docker compose start annotator
```

| Command | What it does |
|---|---|
| `serve` | wait for the database, build its tables the first time, print the banner, and serve on port 8765 |
| `export PROJECT [--include-unfinished]` | write the project's COCO file into `exports/PROJECT/` and print its path |
| `backup` | back the database up into `backups/` and print the file's path |
| `restore FILE [--yes]` | put a backup back in place of the database, after a backup of what is there (it asks you to type `RESTORE`, unless `--yes`) |

`backup` and `restore` come with the next step of the rebuild; until then they say "not
available yet". Every command has `--help`:

```bash
docker compose exec annotator python -m annotator --help
```

A command that cannot do its work says why in one line, and ends with status 1 when it was
refused (a project that does not exist, say) or 2 when the program could not start (a setting
that is missing or wrong, or a database that does not answer).

## Exporting a training set

The training study does not read the database. It reads one **COCO JSON file**, the format that
`pycocotools` and the segmentation libraries know, made from a project's annotations. Make one
whenever a training set is wanted; the expert can go on working meanwhile.

**On the admin screen:**

- On the list, a project's **Export** button makes the file at once, with the usual scope (the
  images that are done), and a sheet says what it made, with a link that downloads it.
- On the project's own screen (**Settings**), the card **Export for training (COCO)** has the check
  box **Include unfinished images**, the **Export** button and the list of the project's earlier
  exports, newest first, each with a link that downloads it.

**On the command line**, which prints the path of the file and nothing else:

```bash
docker compose exec annotator python -m annotator export CariesXrays
docker compose exec annotator python -m annotator export CariesXrays --include-unfinished
```

**Which images.** By default only the images that are `done` (the training study uses no others).
With **Include unfinished images** (`--include-unfinished`) every image of the project is in the
file, each with its status. Either way the annotations are the current version of each one that
was not deleted, and the labels (`categories`) are all of the project's, used or not.

**Where the file is.** `exports/<project>/<project>-coco-<YYYYmmdd-HHMMSS>Z.json` in the
repository folder, the time in UTC, for example
`exports/CariesXrays/CariesXrays-coco-20261020-101500Z.json`. (Inside the container the folder is
`/app/exports`, and that is the path the command prints; it is the same folder.) The training config
names that exact file.

- **Nothing is overwritten, and the program deletes nothing.** Two exports in the same second get
  `-2`, `-3`... after the time. Throw old files away yourself when you no longer need them: a
  result stays traceable to the file it was trained on for as long as that file is kept.
- **One moment.** The file shows the project as it was when the export began, even if the expert
  saved drawings while it ran. An image is not "done" in one part of the file and "in progress" in
  another.
- **Whole, or not there.** The file is written under a hidden temporary name and then renamed, so a
  file with an export's name is always complete. If the folder cannot be written, the export says
  so with the system's reason (`Permission denied`, `No space left on device`) and leaves nothing
  behind.
- **Private.** `exports/` is not committed (`.gitignore`): it holds data derived from patients.

**What is in it.** The standard COCO keys, plus fields that standard tools ignore (spec 8.1 lists
them all). In short:

```json
{
  "info": {"description": "CariesXrays expert annotations", "version": "1",
           "date_created": "2026-10-20T10:15:00.000+00:00", "project": "CariesXrays",
           "images_dir": "cariesxrays/images", "scope": "finished"},
  "licenses": [],
  "categories": [{"id": 1, "name": "Cárie", "supercategory": "", "color": "#e6194b"}],
  "images": [{"id": 17, "file_name": "000001.png", "width": 1976, "height": 976, "image_key": "000001",
              "status": "done", "queue_group": "test_expert_priority", "annotator": "pai",
              "done_at": "2026-10-19T17:02:11.000+00:00", "active_seconds": 312.5,
              "reference_boxes": [{"box_id": "000001_b00", "bbox": [50, 50, 50, 50],
                                   "linked_annotations": [42], "wrong_box": false, "reason": null}]}],
  "annotations": [{"id": 42, "image_id": 17, "category_id": 1,
                   "segmentation": {"size": [976, 1976], "counts": "..."},
                   "area": 1600, "bbox": [50, 50, 40, 40], "iscrowd": 0,
                   "attributes": {"unsure": false, "source": "box", "linked_boxes": ["000001_b00"],
                                  "annotator": "pai", "version": 3, "active_seconds": 41.2,
                                  "created_at": "...", "updated_at": "..."}}]
}
```

- **Numbers are the database's.** `images[].id`, `annotations[].id` and `categories[].id` (the
  label's number) are the same in every export of a project. Each list is sorted by `id`.
- **Boxes are `[x, y, width, height]`**, as COCO writes them (the annotator's own API says
  `[x0, y0, x1, y1]`). `file_name` is relative to `info.images_dir`, which is relative to `data/`.
- **Masks are exact.** `segmentation` is run-length coded by `pycocotools`, so a hole in a lesion
  is a hole and every pixel is kept. `area` is the number of pixels drawn.
- **`reference_boxes`** are the boxes of the image with what the expert said of each: `wrong_box`
  and `reason` come from his latest decision, and `linked_annotations` are the annotations (not
  deleted) that cover the box. `attributes.source` is `box`, `expert_added` (a lesion the boxes
  missed) or `null` (a project without boxes).

To look at a file with the library the training study uses:

```python
from pycocotools.coco import COCO

coco = COCO("exports/CariesXrays/CariesXrays-coco-20261020-101500Z.json")
annotation = coco.dataset["annotations"][0]
mask = coco.annToMask(annotation)      # 0 and 1, one row for each row of the image
```

If an export fails with `Permission denied` on Linux, the `exports` folder belongs to root (Docker
makes a folder that does not exist, as root): `mkdir exports` and `sudo chown 1000 exports`, and
export again. On a Mac with Docker Desktop this does not happen.

## Backups

The expert's annotations are in the database, in the Docker volume `pgdata`, and nowhere else.
The backups (an automatic one at every start of the server, and one whenever it is asked for)
come with a later step of the rebuild. Until then nothing copies the database, so:

- **never run `docker compose down -v`**: `-v` deletes the volumes, and the database with them.
  (`docker compose down`, without `-v`, keeps them.)

## Run the tests

```bash
annotator/.venv/bin/pytest annotator/tests -q
node --test annotator/tests/js/
```

The first checks the server, the commands and the icons; the second the page's plain JavaScript
(coordinate maths, lasso fill, the drawing-mode state machine, the texts) with no browser. The
second needs Node.js 22.7 or later (20.19 or later also works). What only the iPad can answer is in
the manual [checklist](docs/ipad_checklist.md).

## Development (no iPad, no real data)

With the stack running ("Start"), make the two practice projects:

```bash
annotator/.venv/bin/python annotator/scripts/make_dev_project.py
```

It writes a tiny made-up dataset (`annotator/annotator/devdata.py`) into `data/dev/` (pictures,
boxes and a queue file) and `data/dev-plain/` (pictures only), and then asks the server to make
the projects `dev` and `dev-plain` from them, through the admin API, as the admin screen does. It
logs in with `ANNOTATOR_ADMIN_PASSCODE` from `.env`. A project that exists is left as it is, so it
is safe to run again. `--data-only` writes the files and stops, with no server needed; `--data DIR`
and `--url URL` point it elsewhere.

Then open `http://localhost:8765/?desktop=1` and log in with the expert's passcode.

`?desktop=1` is for development only, never for the iPad: the left mouse button then acts as the
Pencil, the wheel (or a trackpad pinch) zooms and a drag with the right button pans. The figures of
the expert guide were captured this way, at 1024 x 1366 (an iPad held upright).

The server runs what its image holds, so after a change to the code (`annotator/annotator/`) or to
the page (`annotator/web/`), build the image again and restart the server with it:

```bash
docker compose up -d --build
```

`annotator/scripts/make_icons.py` draws the Home Screen icons in `annotator/web/icons/`; the
committed files are the result, so it only needs running after changing the drawing:

```bash
annotator/.venv/bin/python annotator/scripts/make_icons.py
```
