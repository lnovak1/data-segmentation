# iPad annotator

A small web app for drawing labelled masks on images with an iPad and an Apple Pencil. A server
runs on the Mac (or the PC), the iPad opens it in Safari, and the expert traces lesions (or
anything else) and gives each one a label. Images never leave your own machine or network: the
page loads nothing from the internet. Nor are they stored on the iPad: every answer of the
server's API says `Cache-Control: no-store`, so Safari keeps no copy of an X-ray or of a saved
mask. (The page's own files are kept, and checked for a newer version each time; a drawing that
is not saved yet is kept on the iPad until it is, so that a reload does not lose it.)

This folder is a self-contained sub-project: it has its own `pyproject.toml`, virtual
environment and tests, and it never imports anything from `training/`. The two meet only through
files on disk (the export, below).

- For the expert (Portuguese first, then English): [docs/guia_especialista.md](docs/guia_especialista.md).
  It is Markdown with pictures: open it in any Markdown viewer and print it or save it as a PDF
  for him.
- To run on the real iPad before the expert starts: [docs/ipad_checklist.md](docs/ipad_checklist.md)

All commands below are run from the repository root.

## Setup

```bash
python3 -m venv annotator/.venv
annotator/.venv/bin/pip install -e "annotator[dev]"
```

Python 3.12 or newer is required. (`[dev]` adds the test tools.)

## Before the expert starts

1. **Agree the lesion boundary** with the expert: what exactly counts as the edge of a caries
   lesion. Write the agreed definition into the guide (`docs/guia_especialista.md`, section
   "Borda da lesão" and its English twin) and into the app's instructions screen (the key
   `instructions.boundary`, Portuguese and English, in `annotator/web/js/i18n.js`). Until then
   both say "(definição da borda da lesão: a definir com o especialista)".
2. **Create the real project** (next section) and start the server with the passcode the expert
   will use (see "Start the server").
3. **Run the iPad checklist** (`docs/ipad_checklist.md`) on the real iPad, on the real project,
   with the 10-lesion timing trial, and fix whatever fails. It needs the real project: items 10,
   11 and 22 and the timing trial are about real X-rays.

## Create a project

Everything is organised in projects. A project is a folder `annotator/projects/<name>/` holding
a small `project.yaml` that says where its images (and, optionally, reference boxes and a
priority queue) live. Each project has its own labels, annotations and exports.

For the real project, once `data/cariesxrays/` exists (the data-preparation plan makes it):

```bash
annotator/.venv/bin/python -m annotator new-project CariesXrays \
    --images data/cariesxrays/images \
    --boxes data/cariesxrays/boxes.json \
    --queue data/cariesxrays/splits.json \
    --queue-order test_expert_priority,test,val,train \
    --export data/cariesxrays/expert
```

Then start the server (next section). The queue begins with the 250 `test_expert_priority`
images.

Only `--images` is required. Without `--boxes` the box features are hidden. Without `--queue`
the images are queued in filename order; `--queue` needs `--queue-order` too (the groups of the
file, first to work on first), or the queue file has no effect. `--export` says where exports go
(default: `annotator/projects/<name>/export`); since each export replaces that folder as a whole,
`new-project` refuses a folder that is not new, empty or an earlier export of this project (see
"Export for the training code"). Project names use letters (A-Z, a-z), digits, `_` and `-` only,
up to 64 characters. Run `annotator/.venv/bin/python -m annotator new-project --help` for all
options.

## Start the server

```bash
annotator/.venv/bin/python -m annotator serve --passcode 482913
```

Choose a passcode the expert knows, of six digits or more so that guessing it takes days (482913
is only an example), and always start the server with it. Without `--passcode` the server makes a
new random six-digit one at every start, and whenever the iPad asks for the passcode again,
someone would have to read him the new one. A short alias (in `~/.zshrc` on the Mac) makes the
command always the same:

```bash
alias anotador='cd /path/to/dental_segmentation && caffeinate -i annotator/.venv/bin/python -m annotator serve --passcode 482913'
```

The server first makes an automatic backup of every project (see "Backups"), then prints the
**passcode** to type on the iPad, the addresses to open, a **QR code** for the first of them,
and the projects it found, each with the time of its last backup:

```
iPad annotator is running.

  Passcode:  482913

  Open on the iPad (it must be on the same Wi-Fi):
      http://192.168.1.20:8765
  Over Tailscale:
      http://100.101.102.103:8765
  On this computer:
      http://localhost:8765

  Point the iPad's camera at this to open the first address:

    <QR code>

  Projects:
      CariesXrays   ...
                    último backup: 2026-10-12 08:05

  Press Ctrl+C to stop.
```

(The "Over Tailscale" lines appear only if the `tailscale` program answers.)

- **Projects are read once, when the server starts.** After creating a project, or adding image
  files to one, stop the server with Ctrl+C and start it again.
- **The login lasts while it is used.** The iPad stays signed in through restarts of the server
  and whatever the passcode is: the login is a signed cookie, good for 14 days, and the server
  renews it once a day while the app is used. So the passcode is asked again only after 14 days
  in which the app was not opened at all. The cookie's key is kept in
  `annotator/projects/.secret`. Deleting that file and starting the server again logs everybody
  out (a server that is running keeps the key it read when it started).
- **Guessing the passcode is slow on purpose.** Login attempts from all devices wait in one line,
  one attempt per second, and a wrong passcode is answered a second later. With more than ten
  attempts waiting, the app says "Aguarde um momento e tente novamente." (wait a moment and try
  again). Typing the right passcode with nobody else in line is answered at once.
- Other options: `--port` (default 8765), `--host` (default `0.0.0.0`, which is what lets the
  iPad in; `127.0.0.1` is this Mac only) and `--root` (the folder of the projects, default
  `annotator/projects`). Every command has `--help`.
- Keep the Mac awake and plugged in while the expert works: if it sleeps, saves fail with "Sem
  conexão com o servidor". `caffeinate -i` in front of the command does it (as in the alias).

## Open it on the iPad

- **Same Wi-Fi:** point the iPad's camera at the QR code and tap the banner it shows, or type the
  first address in Safari. Enter a name and the passcode. The name is remembered.
- **Tailscale** (also away from home): install Tailscale on the Mac and the iPad, signed in to the
  same account, and open the "Over Tailscale" address. If the banner has no such line, the Mac's
  Tailscale address (100.x.y.z) is shown in the Tailscale menu; `http://<that address>:8765` works
  the same.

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
- If macOS asked whether Python may accept incoming connections, the answer must be Allow.
- Is the Mac awake, with the server still running? Is the address the one the banner shows now?
- If `serve` ends with "address already in use", an older copy of the server is still running
  (its passcode is the one it printed when it started). Press Ctrl+C in its window, or start
  this one with another `--port`.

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
and add *that* address to the Home Screen: full-screen mode is most reliable over HTTPS. The
server is started as above. `tailscale serve status` shows what is served and `tailscale serve
reset` switches it off.

## Export for the training code

```bash
annotator/.venv/bin/python -m annotator export CariesXrays
```

This writes the annotations in the shared format into the project's `export_dir` (for CariesXrays,
`data/cariesxrays/expert/`) and prints how many labels, images and annotations it wrote:

```
labels.json                  the label list
manifest.csv                 one row per image: status, annotator, annotations per label, boxes...
semantic/<image>.png         the label id of every pixel (0 background, 255 ignore)
instances/<image>.png|json   one id per annotation, with its label, boxes and overlaps
```

The format is written out in `annotator/annotator/export.py`. Each export also holds a hidden
file, `.annotator-export`, that says which project it is of (`{"project": "CariesXrays"}`); the
training code reads only the four entries above.

- **Only images with status `done` count as expert-labelled.** Images that have drawings but are
  not done are exported as they stand; the `status` column of `manifest.csv` tells them apart, and
  the training code uses only the `done` ones.
- **`done` means that every box was dealt with**, also after corrections. If the expert corrects
  a done image in review (deletes or unlinks the only annotation of a box, draws it again into
  another box, or takes back a "wrong box") and so leaves a box with no annotation and no flag,
  the image goes back to the queue (`in_progress`), the app tells him so, and it is done again
  when he taps **Imagem concluída**.
- **Each export replaces the previous one as a whole**, so `export_dir` may only be a new folder,
  an empty one, or one with an earlier export of the same project (names that start with a dot,
  such as `.DS_Store`, do not count). The export refuses, and `new-project` refuses already when
  the project is made, an `export_dir` that is or holds a project folder (this one's or another
  project's), that is inside a project's `state/` or `backups/`, that is or holds the images, the
  boxes file or the queue file, that holds files of its own, or that holds the export of another
  project (its `.annotator-export` names that project). Nothing is changed when it refuses: give
  the export a folder of its own.
- It is safe to run while the server runs; the export is a snapshot of that moment.

## Backups

The expert's annotations exist nowhere else. **Every start of the server makes a backup** of each
project that works, before the banner: `backups/auto-<YYYYmmdd-HHMMSS>.zip` in the project's
folder. The newest 10 of those are kept and older `auto-` zips are deleted; no other zip is ever
deleted. If a backup fails, `serve` prints one warning line and starts all the same. Under each
project the banner shows `último backup: <date and time>` (the newest zip of either kind, or
`nenhum`): an old date there means that the automatic backups are not working.

A backup can also be made by hand, at any time, and is then kept for good:

```bash
annotator/.venv/bin/python -m annotator backup CariesXrays
```

This writes `annotator/projects/CariesXrays/backups/<YYYYmmdd-HHMMSS>.zip` (the Mac's clock),
holding the database, every mask file and `project.yaml`. The images, the display cache and the
exports are not in it: they can be made again. It is safe to run while the server runs. Copy the
zips to another disk now and then: a backup on the same disk does not survive the disk.

**To restore a backup:** stop the server (Ctrl+C), put the current `state/` folder aside, and
unzip the backup into a new one:

```bash
cd annotator/projects/CariesXrays
mv state state-before-restore
unzip backups/20261012-181500.zip -x project.yaml -d state
cd ../../..
```

Then start the server again. When the restored work looks right, delete `state-before-restore`.
Do not unzip over the existing `state/`: a leftover `annotations.sqlite-wal` file of the old
database could be mixed into the restored one. Every start of the server makes a new automatic
backup and deletes the oldest `auto-` zips beyond ten, so before you start it while you still need
an older automatic backup, copy that zip somewhere else (or rename it so that its name no longer
starts with `auto-`, which also keeps it for good).

## Run the tests

```bash
annotator/.venv/bin/pytest annotator/tests -q
node --test annotator/tests/js/
```

The first checks the server, the commands and the icons; the second the page's plain JavaScript
(coordinate maths, lasso fill, the drawing-mode state machine, the texts) with no browser. The
second needs Node.js 22.7 or later (20.19 or later also works). What only the iPad can answer is in
the manual [checklist](docs/ipad_checklist.md).

## Development setup (no iPad, no real data)

```bash
annotator/.venv/bin/python annotator/scripts/make_dev_project.py
annotator/.venv/bin/python -m annotator serve --root annotator/dev-projects --passcode 1234 --port 8765
```

The first command makes two tiny practice projects in `annotator/dev-projects/`: `dev` (with
boxes and a queue) and `dev-plain` (images only). The second is the `annotator-dev` entry of
`.claude/launch.json`. Open `http://localhost:8765/?desktop=1` and type the passcode, 1234.

`?desktop=1` is for development only, never for the iPad: the left mouse button then acts as the
Pencil, the wheel (or a trackpad pinch) zooms and a drag with the right button pans. To start
again from nothing, delete `annotator/dev-projects/` and run the script again. The figures of the
expert guide were captured this way, at 1024 x 1366 (an iPad held upright).

`annotator/scripts/make_icons.py` draws the Home Screen icons in `annotator/web/icons/`; the
committed files are the result, so it only needs running after changing the drawing:

```bash
annotator/.venv/bin/python annotator/scripts/make_icons.py
```
