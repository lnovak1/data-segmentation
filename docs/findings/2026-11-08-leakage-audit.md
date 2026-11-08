# Leakage audit of the COCO person manifest (2026-11-08)

The record `docs/protocol.md` §2, D08, D35 and D36 ask for before the freeze. The first manifest passed D08's
thresholds but failed the visual check; the second added the Flickr rule (D35) and showed a gap in the drops;
the third closes it (D36). This note records each audit and the evidence behind both changes.

## 1. First manifest: rejected

| | |
|---|---|
| MLflow run | `6f82c76074a34bd7ad35c917b09b7add` (`manifest/v1`, experiment `coco-person`), on the training PC |
| Code | `ff6abf7`, finished 2026-11-08 17:33 UTC (about 24 min) |
| Manifest | SHA-256 `0683d0eba7f5c460d1bfd66965c1d76ad5475639f989e8b61a42d7f11c0305be`, never committed |
| COCO annotations zip | SHA-256 `113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268` |
| Rules (D08) | linked if pHash distance ≤ 8 bits or encoder-feature cosine ≥ 0.95 |

It split 19,987 pool images (20,000 drawn, 13 dropped as copies of test images) into 5 folds, with 29
near-duplicate groups, all pairs. For every fold, each validation image against the nearest train image of its
run, and each test image against the nearest pool image:

| | n | cosine median | cosine 99th pct. | cosine max | pHash min |
|---|---|---|---|---|---|
| Folds 0–4 (val vs. train) | 3,997–3,998 each | 0.835–0.837 | 0.918–0.921 | 0.9467–0.9494 | 10 |
| Test vs. pool | 5,000 | 0.838 | 0.921 | 0.9487 | 10 |

No pair reached a threshold, so the audit reported no violations. **The visual check failed.** Leonardo Novak
saw the same people in different pictures, and a closer look at the page's 78 distinct pairs (50 rows of
train/validation pairs, each pair seen from both folds, and 50 pool/test pairs) found about 23 pairs from the
same shoot:

- **train/validation:** the same locomotive at one station, the same desk, two cross-country skiers at one
  race (twice), the same airliner, the same bird, the same batter, the same cake, the same man by a road, the
  same wedding couple;
- **pool/test:** the same couple with a cake, the same pizza table, the same cat with a mouse, the same tennis
  player (twice), the same zebra plain, the same man in a kilt, the same bear, the same surfer at sunset, the
  same ski slope, the same kitchen, the same swan, the same batter.

They sat at cosine 0.921–0.949, while look-alikes from different scenes (bathrooms, ski slopes, elephant herds,
desks) reached 0.93. Same-shoot pairs continued to the page's last row, so there are more below it. No cosine
cut-off separates the two: the global features of the ImageNet encoder say "similar scene", not "same shoot".

## 2. Evidence for the "uploaded together" rule (D35)

COCO records each image's Flickr URL, which contains the Flickr photo id. Flickr numbers photos in upload order,
so one person's photos of one event get nearby ids. For the labelled pairs (annotations zip as above):

| Labelled pairs | n | Flickr id gap |
|---|---|---|
| Same shoot | 23 | 10; 162; 252; 325; 514; 1,030; 1,342; 1,446; 2,186; 2,478; 5,946; 6,558; 20,262; 117,218; 510,725; 540,493; 542,265; 617,091; 634,173; 769,425; 816,517; 1,120,789; 316,222,469 |
| Uncertain (same people or place, different day?) | 14 | 36.7 million to 8.5 billion |
| Different scenes | 41 | 33,064; 600,227; 1,858,337; the other 38 from 92 million to 6.7 billion |

- 22 of the 23 same-shoot pairs are at most 1.12 million ids apart. The exception is the locomotive, probably
  photographed by two different people.
- The three different-scene pairs with close ids are the same event: two night shots of one road, two players
  at one US Open, two pitchers in one game. Linking them is right.
- The id alone is not enough. Test photos with an unrelated pool photo within 10 ids: 6; 100: 14;
  1,000: 70; 10,000: 320; 100,000: 1,955 (of 5,000).

So D35 links two images when their ids are at most 2,000,000 apart (above every same-shoot gap but the
locomotive's) **and** their features have cosine ≥ 0.85 (above the median nearest-neighbour cosine, 0.837, so a
stranger's photo uploaded nearby rarely passes). The rebuilt audit page lists the rule's links with the lowest
cosine, to check what it catches at its weakest.

## 3. Second manifest, with the Flickr rule: superseded by the chain fix

| | |
|---|---|
| MLflow run | `54df181afa15436790b03ddb2cc77314`, code `f1ff013`, finished 18:06 UTC (about 21 min) |
| Manifest | SHA-256 `24ae0049591b54eb65a11443ece96c427a75358958d127918dc78ee8a2fbc376`, never committed |
| Pool images dropped, linked to a test image | 132 (127 pairs linked by the Flickr rule) |
| Pool used | 19,868 in 5 folds of 3,973 or 3,974 |
| Groups | 256: 240 pairs, 15 of three, 1 of four (the Flickr rule linked 274 pool pairs) |
| Closest pair, cosine (val vs. train / test vs. pool) | 0.9494 / 0.9416 (was 0.9494 / 0.9487) |
| Violations | none |

**Visual check.** Of the burst pairs found in §1, none is left on the page (the cake, the bird, the airliner, the
skiers, the batter, the wedding couple, the cat, the couple with a cake). What remains:

- **One clear same-shoot pair, uploaded far apart:** the man in a kilt (pool `000000351991`, test
  `000000042102`), 117 million ids apart; its copy 2,186 ids from the test photo was dropped. No id rule can catch
  it.
- **The same object or place, probably different photographers or days:** the locomotive (316 million ids
  apart), a clock tower and a purple triple-decker bus (train/validation, 1.5 and 5.3 billion apart), a freight
  train at one trackside spot (55 million), zoo elephants (37 million).
- Everything else on the page is look-alikes: ski slopes, elephant herds, bathrooms, desks, trains.

**What the Flickr rule catches at its weakest.** Of about 40 links at cosine 0.850–0.861 (the lowest on the
page), about 35 are the same shoot: the same street performer, rider, tennis players, frisbee game, teddy bears,
giraffe, cats, bears, pizza table, cabin rooms. About five are different scenes, and each costs one image. So the
0.85 floor is conservative: there are same-shoot pairs below it that it does not link. The floor stays at 0.85
(D36); this residual is part of the limitation below.

**A gap in the drops.** A pool image was dropped only when linked to a test image directly; one linked only to a
dropped pool image stayed (a burst of three with one photo in test). D36 drops every pool image connected to a
test image through any chain of links.

## 4. Third manifest, with chain drops: the frozen manifest

| | |
|---|---|
| MLflow run | `0c764e735e9d4fc383c6b2f70384cf22`, code `a53a28f`, finished 19:14 UTC (about 22 min) |
| Manifest | `manifests/coco_person_v1.json`, SHA-256 `662d5ce837c83525e14ea68ff7452dcad70a2a57a011946112fadadbb524bf1b` |
| Rules | pHash ≤ 8 bits, or cosine ≥ 0.95 (D08), or Flickr ids ≤ 2,000,000 apart with cosine ≥ 0.85 (D35); drops follow chains (D36) |
| Test | 5,000 images (all of val2017): 2,307 with no person, 1,370 small, 1,323 large |
| Pool images dropped, connected to a test image | 141 of the 20,000 drawn, 9 of them only through a chain |
| Pool used | 19,859 in 5 folds of 3,971 to 3,973, each about 1,820 none, 1,076 small, 1,076 large |
| Groups | 256: 240 pairs, 15 of three, 1 of four; the Flickr rule linked 274 pool pairs and 127 pool/test pairs |
| Violations | none |

| | n | cosine 99th pct. | cosine max | pHash min |
|---|---|---|---|---|
| Folds 0–4 (val vs. train) | 3,971–3,973 each | 0.915–0.917 | 0.945–0.9494 | 10 |
| Test vs. pool | 5,000 | 0.919 | 0.9416 | 10 |

**Visual check.** The pool/test pairs on the page are those of §3. Six train/validation pairs are new, because the
folds moved with the smaller pool: skiers, elephants, zebras, and one city bus route ("41 Crosstown")
photographed 832 million ids apart; none is the same shoot. Claude went through every pair on the page; Leonardo
Novak reviewed the page and approved the freeze on 2026-11-08.

**Known residual leakage, reported as a limitation.**

- Same-shoot photos uploaded far apart in time: one is visible on the page, the man in a kilt (pool
  `000000351991`, test `000000042102`, cosine 0.9295).
- The same object or place photographed by different people or on different days: a locomotive, a clock tower,
  a triple-decker bus, a bus route, a trackside spot, a zoo enclosure.
- Same-shoot pairs uploaded together but with cosine below 0.85, which D35 does not link (its weakest links at
  0.85 were still mostly the same shoot).

How many there are is not known: among the 100 closest pairs on the page, one is clearly the same shoot, against
about 23 on the first manifest's page. They are in the data both optimizers see, so they can raise both arms'
scores, but they favour neither arm in the paired comparison the study reports.
