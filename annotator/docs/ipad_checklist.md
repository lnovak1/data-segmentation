# iPad checklist

What a program cannot tell us: how the annotator behaves on the real iPad, with the real Apple Pencil, in Safari. Safari treats the Pencil, fingers and the keyboard differently from one iPadOS version to the next, so this list is run on the actual iPad **before the expert starts**, and again after an iPadOS update. A failure is fixed (and the item run again) before the first session.

**Status: not run yet.** The table is empty on purpose: it is filled in on the iPad.

| | |
|---|---|
| Date | |
| Tester | |
| iPad model | |
| Apple Pencil (1st gen, 2nd gen, USB-C, Pro) | |
| iPadOS / Safari | |
| Server (Mac model, Wi-Fi / Tailscale / HTTPS) | |
| Project (real CariesXrays / practice `dev`) | |

## How to run

1. **On the Mac**, start the stack, `docker compose up -d` (see "Start" in the README), and keep the Mac awake. Then work on:
   - the real project, CariesXrays, best for the items about bright enamel and fillings (it is made on the admin screen);
   - or the practice projects, made with
     `annotator/.venv/bin/python annotator/scripts/make_dev_project.py`. That adds `dev` and
     `dev-plain` to the database of the stack that is running, which is the expert's: archive them
     on the admin screen when the checklist is done. ("Development" in the README shows a side
     stack, with a database of its own, that has no such effect.)
2. **On the iPad**, on the same Wi-Fi (or over Tailscale): point the camera at the QR code of the banner (`docker compose logs annotator` shows it), or type the address, and sign in with the name and the passcode. (Item 18 is exactly this; do it first.)
3. Go through the items below in order. For each one, write `pass` or `fail` and, in Notes, what you saw (a failure that is only annoying still gets a note). Fill in the iPadOS and Safari columns once and copy them down. Safari comes with iPadOS and has the same version number (iPadOS 18.2 has Safari 18.2).
4. Items marked **H1** or **H2** have a first suspect; see "Hints from development" below the table.
5. Finish with the timing trial.

Buttons are named as the Portuguese interface shows them, which is the default (tap **EN** on the project screen for the English ones).

## The items

| Item | Expected | iPadOS | Safari | Pass/fail | Notes |
|---|---|---|---|---|---|
| **Pencil and fingers** (image screen) | | | | | |
| **1.** The Pencil draws only in drawing mode | Before **Desenhar** the Pencil leaves no mark (a tap selects an annotation or a box). After **Desenhar** it paints. After **Concluir**, with the label picker open, it does not paint | | | | |
| **2.** A resting palm never paints | With the whole hand on the glass while the Pencil draws, only the Pencil's line appears; the picture does not jump, pan or zoom. **H2** | | | | |
| **3.** A pinch zooms and keeps the drawing aligned | Pinching in drawing mode zooms the picture and the drawing together: strokes already drawn stay on the same spot of the X-ray, and the next stroke lands under the Pencil tip. **H1, H2** | | | | |
| **4.** A one-finger drag pans (not zoom) | One finger moves the picture. It never zooms and never draws | | | | |
| **5.** A two-finger tap undoes | A quick tap of two fingers (down and up within 0.3 s, hardly moving) removes the last stroke in drawing mode. A slow press, or a drag, does not. **H1, H2** | | | | |
| **6.** The page itself never zooms | A double-tap on the toolbar buttons or on the Anotações panel, and a pinch on the toolbar or on the panel: the page does not zoom and the toolbar keeps its size. (A pinch on the picture zooms the picture only.) **First suspect:** see "The page zooming" below | | | | |
| **7.** Hovering the Pencil never draws | On an iPad and Pencil that support hovering (recent iPad Pro and iPad Air models, with the Apple Pencil 2nd gen or Pro): in drawing mode, hold the Pencil just above the glass and move it: no mark. Only touching draws. Write `n/a` if yours does not hover | | | | |
| **8.** Pressure changes the brush width | A light touch gives a thin line (about a third of the chosen **Tamanho**), a hard one the full width, and the width changes smoothly along a stroke | | | | |
| **9.** Fast strokes stay smooth | A quick circle and a quick zig-zag with the brush are smooth curves, not straight pieces with corners, and have no gaps (this needs the coalesced Pencil events) | | | | |
| **10.** The cyan active drawing is visible on bright enamel and fillings | On real X-rays, the drawing in progress (light cyan, 45 % opaque) can be seen clearly on the brightest parts. If not, say where; the colour is `DRAWING_COLOR` and `DRAWING_OPACITY` in `annotator/web/js/drawing.js` | | | | |
| **11.** Unselected saved annotations stay visible at their faded level | With one annotation selected (tap its row), the others fade to about 16 % (45 % x 35 %) and can still be seen, also on bright areas. If not, see `SAVED_OPACITY` and `FADED_OPACITY` in `annotator/web/js/saved-layer.js` | | | | |
| **12.** Tapping a thin annotation with the Pencil selects it | Outside drawing mode, a Pencil tap on a thin annotation (a line a few pixels wide) selects it: its row opens in the panel and the view zooms to it. A tap on empty picture lets go of the selection | | | | |
| **Label picker** | | | | | |
| **13.** The picker works with the on-screen keyboard open | After tapping **+ Nova etiqueta**, the keyboard opens, the text field stays visible and **Criar** and **Salvar** can be tapped without closing the keyboard. Try portrait and landscape | | | | |
| **14.** The picker works with Scribble handwriting | With Scribble on (Settings, Apple Pencil, Scribble), writing a name in the field with the Pencil turns into text; **Criar** and then **Salvar** work | | | | |
| **15.** English labels fit | Tap **EN** on the project screen (the PT / EN buttons are hidden on the image screen), then open an image: the toolbar, the panel, the picker and the questions show English texts with no cut-off words and no overlapping buttons, in both orientations | | | | |
| **Install, login, address** | | | | | |
| **16.** "Add to Home Screen" opens full-screen with the icon | After Share, **Add to Home Screen**, the icon is a white tooth on dark blue named "Anotador". Opening it shows the app with no Safari bars. (The first launch may ask for the name and passcode again.) | | | | |
| **17.** The login cookie works | Sign in, close Safari completely (swipe it away) and open the address again: the passcode is not asked. Then restart the server (`docker compose restart annotator`): the iPad still works without asking | | | | |
| **18.** The QR code of the banner opens the app | With the camera on the QR code on the Mac's screen, the iPad offers to open the address, and Safari shows the sign-in screen | | | | |
| **When things go wrong** | | | | | |
| **19.** A reload mid-drawing offers to restore | Draw something, wait two seconds, reload the page (Safari's reload button; a Home Screen app has none, so close it from the app switcher and open it again): **Restaurar desenho não concluído?** appears. **Restaurar** brings the drawing back in the same place, and you can keep drawing and **Salvar** | | | | |
| **20.** No connection during Salvar | Draw, **Concluir**, pick a label, then cut the connection: switch Wi-Fi off, or stop the server with `docker compose stop annotator` (an iPad that reaches the Mac over Tailscale stays connected on cellular with Wi-Fi off). Tap **Salvar**: a message says the annotation was not saved and you are back in drawing mode with the drawing intact. Switch Wi-Fi on again (or start the server again: `docker compose start annotator`), **Concluir** and **Salvar** again: exactly one annotation is saved, with no duplicate and nothing lost | | | | |
| **21.** The app works after the iPad sleeps and wakes | Lock the iPad for a minute in the middle of a session (once with an unfinished drawing), then unlock: the app is where it was, or offers to restore the drawing; the Pencil, the fingers and **Salvar** work; there is no phantom second finger. **H2** | | | | |
| **Image adjustments** | | | | | |
| **22.** The brightness, contrast and gamma sliders respond acceptably | On a real full-size X-ray, drag each slider: the slider follows the finger smoothly and the picture updates a moment after you stop (it waits 0.1 s, then works through the whole image). Write down how long it takes. **Inverter** and **Restaurar** work | | | | |

## Hints from development (first suspects)

- **H1: pinch and two-finger tap depend on Safari's `isPrimary` behaviour.** The viewer takes a touch with `isPrimary` true for the first finger on an empty glass, so it forgets any finger it still thinks is down; a pinch and a two-finger tap need the second finger to be *not* primary. If a pinch never starts or jumps, or the two-finger tap never undoes, look first at `#touchDown` in `annotator/web/js/viewer.js` (how `isPrimary` and the list of touches are used).
- **H2: lost Pencil or finger lifts heal on the next touch.** Safari can drop a `pointerup` or `pointercancel`. The viewer repairs itself at the next touch: a new Pencil touch ends the unfinished stroke (otherwise two strokes would be joined by a straight line), and a new primary touch forgets fingers that never lifted. So a stuck stroke or a phantom second finger should go away with the next touch. Note it all the same if it happens often, or does not go away.
- **The page zooming (item 6).** iOS has ignored `user-scalable=no` since iOS 10, so the page is kept still by code, with three guards while an image is open. If the page still zooms, the first suspects are the two that cover the toolbar and the panel: `blockPageGestures` in `annotator/web/js/image-screen.js`, which refuses Safari's pinch gestures (`gesturestart`, `gesturechange`, `gestureend`) on the whole page, and `touch-action: pan-x pan-y` on `.image-screen` (with `pan-y` on the scrolling list, `.annotations-body`) in `annotator/web/app.css`, which takes the pinch and the double-tap zoom away from the toolbar and the panel. Check that the listener is on `document` while the image is open, and which element was touched (a scrolling box starts the `touch-action` reckoning afresh, so it needs a value of its own). The third guard, `blockPageZoom`, covers the picture only. A double tap on the toolbar is deliberately left to `touch-action`: refusing it in code would swallow the second tap of a button tapped twice.

## Timing trial: 10 lesions

How long does one real annotation take? The answer decides how much of the queue the expert can do, and the scope is adjusted to match it.

Annotate 10 real lesions on real X-rays (the priority images), working the way the expert will: from tapping **Desenhar** to tapping **Salvar**, drawing included and the label chosen. Time them with a stopwatch, or read what the app measured: it counts the seconds from **Desenhar** to **Salvar**, not counting the time the page is out of view, and the strokes. It can be read while the server runs:

```bash
docker compose exec db psql -U annotator -d annotator -c \
  "SELECT a.annotation_id, i.image_key AS image, round(a.active_seconds::numeric, 1) AS seconds, a.stroke_count AS strokes FROM annotations a JOIN images i ON i.image_id = a.image_id JOIN projects p ON p.project_id = a.project_id WHERE p.name = 'CariesXrays' AND NOT a.deleted ORDER BY a.annotation_id;"
```

(for the practice project, write `'dev'` in place of `'CariesXrays'`.)

| Lesion # | Seconds | Notes |
|---|---|---|
| 1 | | |
| 2 | | |
| 3 | | |
| 4 | | |
| 5 | | |
| 6 | | |
| 7 | | |
| 8 | | |
| 9 | | |
| 10 | | |

- Median: ___ s. Mean: ___ s.
- Lesions per hour: 3600 / median = ___.
- About 600 boxes (250 images): 600 x median / 3600 = ___ hours of drawing.
- Scope decision (everything, or fewer images first): ___

## Summary

- Items passed: ___ of 22. Failed: ___
- What was fixed, and when the failed items were run again: ___
