# Leakage audit of the COCO person manifest (2026-11-08)

The record `docs/protocol.md` §2, D08 and D35 ask for before the freeze. The first manifest passed D08's
thresholds but failed the visual check; this note records why, the evidence for the rule added in D35, and
the audit of the manifest that was rebuilt with it.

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

## 3. Rebuilt manifest

To be added after the rebuild and its visual check.
