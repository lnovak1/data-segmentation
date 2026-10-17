"""A self-contained HTML page for a human to confirm or reject same-patient pairs.

The page needs no server and no internet: open ``grouping/review/index.html`` in any
browser. It shows one candidate pair at a time (the two panoramics side by side) in the
ranked order of ``candidates.csv``, so the most likely repeats come first.

Keys: **Y** = same patient, **N** = different, **U** = unsure, **←/→** = navigate; the same
actions exist as buttons. Decisions are kept in the browser's ``localStorage`` (key
``dentseg-review-v1``), so closing the tab loses nothing. **Export decisions** downloads
``group_decisions.json``, which ``review_groups.py finalize`` reads.

Stopping rule: candidates are ranked by geometric evidence, so once 50 pairs in a row are
"different", the remaining ones are very unlikely to be repeats and the review can stop.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

_PAIR_HEIGHT = 400


def _pair_image(data_dir: Path, row: dict, out: Path) -> None:
    images = []
    for key in ("a", "b"):
        with Image.open(data_dir / "images" / f"{row[key]}.png") as im:
            w, h = im.size
            images.append(im.convert("L").resize((round(w * _PAIR_HEIGHT / h), _PAIR_HEIGHT)))
    header = 28
    canvas = Image.new("L", (images[0].width + images[1].width + 10, _PAIR_HEIGHT + header), 255)
    canvas.paste(images[0], (0, header))
    canvas.paste(images[1], (images[0].width + 10, header))
    draw = ImageDraw.Draw(canvas)
    scores = f"inliers {row['inliers']}  pHash {row['phash_distance']}  cos {float(row['cosine']):.3f}"
    draw.text((6, 6), f"{row['a']}", fill=0)
    draw.text((images[0].width + 16, 6), f"{row['b']}    {scores}", fill=0)
    canvas.save(out, quality=88)


_HTML = """<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Revisão de pares — mesmo paciente?</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#111;color:#eee}
 header{padding:10px 16px;background:#222}
 header p{margin:4px 0;font-size:14px;color:#ccc}
 main{padding:10px 16px}
 img{max-width:100%;height:auto;display:block;margin:8px 0;background:#fff}
 button{font-size:16px;padding:8px 14px;margin-right:6px;border-radius:6px;border:0;cursor:pointer}
 .y{background:#2e7d32;color:#fff}.n{background:#c62828;color:#fff}.u{background:#f9a825}
 .chosen{outline:3px solid #fff}
 #status{margin:6px 0;font-size:15px}
 input{font-size:15px;padding:4px}
</style></head><body>
<header>
 <strong>Mesmo paciente?</strong>
 <p>Compare restaurações, coroas, implantes, tratamentos de canal e dentes ausentes. Exposição e
 posicionamento mudam entre visitas; o trabalho dentário não.</p>
 <p>Teclas: <b>Y</b> = mesmo paciente · <b>N</b> = pacientes diferentes · <b>U</b> = incerto ·
 <b>←/→</b> = navegar. Pare depois de <b>50 "diferentes" seguidos</b> e clique em
 <b>Export decisions</b>; salve o arquivo como <code>data/cariesxrays/group_decisions.json</code>.</p>
 <label>Revisor: <input id="reviewer" placeholder="seu nome"></label>
 <button onclick="exportDecisions()">Export decisions</button>
</header>
<main>
 <div id="status"></div>
 <button class="y" id="by" onclick="decide(true)">Y — mesmo</button>
 <button class="n" id="bn" onclick="decide(false)">N — diferente</button>
 <button class="u" id="bu" onclick="decide(null)">U — incerto</button>
 <button onclick="go(-1)">←</button><button onclick="go(1)">→</button>
 <img id="pair" alt="par de radiografias">
</main>
<script>
const PAIRS = __PAIRS__;
const KEY = "dentseg-review-v1";
let state = {pos: 0, decisions: {}, reviewer: ""};
try { state = Object.assign(state, JSON.parse(localStorage.getItem(KEY) || "{}")); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} };
const key = p => p.a + "|" + p.b;
document.getElementById("reviewer").value = state.reviewer || "";
document.getElementById("reviewer").oninput = e => { state.reviewer = e.target.value; save(); };
function streak() {
  let n = 0;
  for (let i = state.pos; i >= 0; i--) { if (state.decisions[key(PAIRS[i])] === false) n++; else break; }
  return n;
}
function render() {
  if (!PAIRS.length) { document.getElementById("status").textContent = "Nenhum par."; return; }
  const p = PAIRS[state.pos], d = state.decisions[key(p)];
  document.getElementById("pair").src = "pairs/" + p.a + "_" + p.b + ".jpg";
  const done = Object.keys(state.decisions).length;
  document.getElementById("status").textContent =
    `${state.pos + 1} / ${PAIRS.length} · decididos ${done} · "diferente" seguidos: ${streak()}`;
  for (const [id, v] of [["by", true], ["bn", false], ["bu", null]])
    document.getElementById(id).classList.toggle("chosen", key(p) in state.decisions && d === v);
}
function go(step) { state.pos = Math.min(PAIRS.length - 1, Math.max(0, state.pos + step)); save(); render(); }
function decide(v) { state.decisions[key(PAIRS[state.pos])] = v; save(); go(1); }
function exportDecisions() {
  const decisions = PAIRS.filter(p => key(p) in state.decisions)
    .map(p => ({a: p.a, b: p.b, same: state.decisions[key(p)]}));
  const blob = new Blob([JSON.stringify({reviewer: state.reviewer, exported_at: new Date().toISOString(),
                                         decisions}, null, 1)], {type: "application/json"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob); link.download = "group_decisions.json"; link.click();
}
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (k === "y") decide(true); else if (k === "n") decide(false); else if (k === "u") decide(null);
  else if (e.key === "ArrowLeft") go(-1); else if (e.key === "ArrowRight") go(1);
});
render();
</script></body></html>
"""


def write_review_sheet(data_dir: Path, min_inliers: int = 15, max_phash: int = 12,
                       max_pairs: int = 3000) -> Path:
    """Write ``grouping/review/index.html`` and one side-by-side JPEG per selected pair.

    Selected rows are those with ``inliers >= min_inliers`` or ``phash_distance <= max_phash``,
    kept in ``candidates.csv`` order and capped at ``max_pairs``.
    """
    data_dir = Path(data_dir)
    review = data_dir / "grouping" / "review"
    (review / "pairs").mkdir(parents=True, exist_ok=True)
    with (data_dir / "grouping" / "candidates.csv").open() as f:
        rows = [r for r in csv.DictReader(f)
                if int(r["inliers"]) >= min_inliers or int(r["phash_distance"]) <= max_phash][:max_pairs]
    for row in rows:
        out = review / "pairs" / f"{row['a']}_{row['b']}.jpg"
        if not out.exists():
            _pair_image(data_dir, row, out)
    pairs = [{"a": r["a"], "b": r["b"]} for r in rows]
    index = review / "index.html"
    index.write_text(_HTML.replace("__PAIRS__", json.dumps(pairs)), encoding="utf-8")
    return index
