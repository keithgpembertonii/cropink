# cropink

Ink straight from raw scan crops of the Herculaneum scrolls, with no traced surface. Three tools:

- **`cropink-strip`**: give it one point in a raw scan. It follows the papyrus sheet through that point, draws the ink on it, and
  saves the sheet as a tifxyz surface for VC3D.
- **`cropink`**: reads a box of scan into a 3D ink volume. No sheet model and no traced surface needed.
- **`cropink-volume`**: does the same for a whole scroll or a range of slices, straight to an OME zarr.

## From one point to a strip

![1.67 square cm of PHerc. 1447 from one point](images/wide_1447.jpg)

PHerc. 1447, wrap 58, from the single point z 13542, y 2467, x 3872. The walk covered **1.67 square cm** in 700 cubes. Afterwards we
compared it with the published trace of that wrap: 94% of it lies on the wrap, and the ink scores AUC 0.903 against the label. A lambda
and a kappa stand out, where the label has them. The delta at the bottom is broken up, the letters at both edges are partial, and there
are other marks around them, several in the band above the writing, which the label does not judge.

The same command, with the same settings, on two more scrolls:

![PHerc. 343 and PHerc. 306B, each from one point](images/wide_343_306B.jpg)

| Scroll | Start (z, y, x) | Area | On the traced sheet | Ink AUC against the hand label |
|---|---|---|---|---|
| PHerc. 1447, wrap 58 | 13542, 2467, 3872 | 1.67 square cm | 94% | 0.903 |
| PHerc. 343 | 10486, 4587, 5808 | 1.31 square cm | 94% | 0.944 |
| PHerc. 306B | 9575, 3111, 3513 | 1.59 square cm | 98% | 0.939 |

These texts were already read by others. We chose the starting points on labelled ink, as a test. When we started from random points
instead, on PHerc. 1447 and 343, six strips showed no letters we could read.

**A tall strip.** From the same point on PHerc. 1447, a narrow strip of 750 cubes ran 3,680 slices (3.2 cm) up and down the wrap in 19
minutes. Where the published trace of wrap 58 exists, 94% of the strip lies on it, at least 80% in every stretch of 200 slices, and none
of it on wrap 60. That includes slices 12,000 to 13,600, where our own attempt to fit the whole scroll at once had failed.

Wraps 58 and 60 are not next to each other: an untraced sheet lies between them, and we could not check against it.

A second tall strip, started on wrap 60, ran 2,558 slices (2.2 cm) before it stopped short of the height we asked for. 94% of it lies on
the published trace of wrap 60 and none on wrap 58. One stretch, slices 12,800 to 13,000, is weaker at 64%, and its ink AUC is 0.741.

![The tall strip, turned on its side: papyrus below, ink above](images/tall_1447.jpg)

## Checked on eight labelled sheets of seven scrolls

Two random starting points on labelled ink per sheet, one setting for all. The labels and the traced surface were used only to pick
the points and to score. Both columns use the same reader (argus v3) on the same pixels.

| Sheet | AUC, one point to strip | AUC, traced surface | On the labelled sheet | Area covered |
|---|---|---|---|---|
| PHerc. 1447, wrap 58 | 0.964 | 0.965 | 100% | 58% |
| PHerc. 1447, wrap 60 | 0.865 | 0.889 | 100% | 97% |
| PHerc. 343 | 0.915 | 0.905 | 98% | 39% |
| PHerc. 306B | 0.902 | 0.923 | 100% | 87% |
| PHerc. 841 | 0.835 | 0.837 | 77% | 47% |
| PHerc. 846B | 0.783 | 0.797 | 93% | 76% |
| PHerc. 846A | 0.530 | 0.676 | 54% | 50% |
| PHerc. 358 | no score | no score | 98%, one strip | 74%, one strip |

![Five strips next to the traced surface and the label](images/strips_labelled.png)

One strip each from five of the scrolls, picked by us as clear examples. Black means no answer, or in the label, not judged.

On six of the eight sheets the strip reads within 0.024 of the traced surface. **It fails on PHerc. 846A**, where it leaves the sheet
about half the time. On PHerc. 841 it leaves the sheet about a quarter of the time. One of the two PHerc. 358 strips stopped at its
first cube, and the other landed only on pixels labelled as ink, so neither gives an AUC. AUC is counted only where strip and labelled
sheet agree, so read it together with the "on the labelled sheet" column, which compares pixels within 5 voxels of that sheet with
pixels directly above or below it by 7 or more. Two strips a sheet is a small sample. The reader's makers trained it on other sheets of
some of these collections; PHerc. 1447 and 841 were not among them.

A strip takes two to three minutes on an Nvidia L4 with both the true and the reversed layer order; the tool reads the reversed order
only with `--check`. An earlier version, with steps of 72 voxels, covered 49% on three PHerc. 1447 points where this one covers 74%.

**Finding where to start is not solved.** We read 1,200 random cubes over 20 scrolls. The ink score did not separate the scrolls that
have been read from those that have not, and it missed the mark we had set in advance on labelled PHerc. 841 (rank correlation 0.32,
mark 0.50).

**Use `--check`.** It reads the strip again with the layers reversed. Ink lies on one face, so a mark that shows both ways is a false
alarm. It is a hint and no more. On the big strip above, 40% of the ink also showed up reversed, in a stretch where the letters are real.

**A result that may save someone time.** We fine tuned argus v3 on 11,949 patches from hand labelled sheets of six collections, chose the
checkpoint on PHerc. 343, 306B and 358, and tested once on PHerc. 1447 and 841. It did not help: mean AUC 0.821 against 0.823 before.

**What is new here and what is not.** Growing a sheet from a seed is not new: see GrowPatch in VC3D and M. Nestorović's seeded sheet
growing. Reading ink in 3D without a mesh is not new either: see Y. Tang's and B. Green's vesuvius-3d-ink, T. Ursin's ink3d, Grudgeboy's incrop-3d-ink, ericnyt's
vesuvius-3d-recto-stos and forrest's ink96 volumes. For a finished 3D ink volume of PHerc. 1447 or 841, use Y. Tang's downloads. We have not found another
tool that goes from one raw scan point to both a sheet and its ink in one step, without a surface prediction volume.

Every surface ink reader needs someone, or something, to trace the sheet first. cropink takes a box of raw scan and the
scroll's centre line. Inside each cube, at most 2.4 mm wide, it finds the sheets, shows them to a surface ink reader, and
writes the answer back as a 3D ink volume.

## Does it lose ink compared with a traced surface?

Very little, on the four scrolls we tried. Same reader (argus v3), same labels, same pixels:

| Scroll | On a traced surface (AUC) | Inside crops (AUC) | Difference |
|---|---|---|---|
| PHerc. 211 | 0.941 | 0.917 | 0.024 |
| PHerc. 358 | 0.987 | 0.964 | 0.024 |
| PHerc. 841 | 0.918 | 0.916 | 0.001 |
| PHerc. 1447, wrap 58 | 0.839 | 0.825 | 0.014 |

![PHerc. 1447](images/1447.jpg)
![PHerc. 841](images/0841.jpg)
![PHerc. 358](images/0358.jpg)
![PHerc. 211](images/0211.jpg)

## What these numbers do not show

- **They compare crops with traced surfaces, and nothing else.** The labels are too tied to the readers to rank readers:
  PHerc. 211 is scored against the Studio model's own map, the PHerc. 358 labels were proposed by Studio and reader v3,
  and the PHerc. 1447 labels were drawn with v8in as a guide. J. Chen has cautioned against 3D use of his PHerc. 841 labels.
- **No new letters.** Text that is hard to read on the traced surface is hard to read here.
- **One small area per scroll**, 242 to 460 cubes each, chosen where labels exist. The traced surface was used only to
  choose which cubes and sheets to compute and score.
- **The table comes from our research script.** This package is the same method cleaned up. Its own real scan check is
  below, on a different patch, so its score should not be set against the table line by line.
- PHerc. 358 loses visible sharpness, more than its score suggests.

## The public PHerc. 841 benchmark

60,213 points on three hand checked segments, proposed by DeepakEz in [villa pull request 2877](https://github.com/ScrollPrize/villa/pull/2877),
with no mesh used for reading. The score is the mean AUC of the three segments. We took the points from Y. Tang's version of the script.

| Method, all with argus v3 | At the surface | Best within 4 voxels |
|---|---|---|
| **cropink 0.2, `--method grain`** | **0.878** | **0.882** |
| [Y. Tang](https://github.com/yupengtang/vesuvius-3d-ink), released file | 0.876 | 0.878 |
| Y. Tang's setting, run by us beside ours | 0.874 | 0.879 |
| cropink, `--method sheets` | 0.862 | 0.868 |
| [T. Ursin's ink3d](https://github.com/ToukoUrsin/ink3d) | 0.795 | 0.855 |
| cropink, first version | 0.693 | 0.828 |

**Most of the first row is Y. Tang's work.** His method fills each cube with surfaces that follow the grain of the papyrus and reads every one. We
kept it, and changed how a tile is read: he averages it with its half turn, we add the two mirror images. That scored higher than his setting on
all three segments, by both measures. The lead is 0.002 to 0.004, and he puts the uncertainty between two readers at 0.02 to 0.03, so call it level.

How we got there: eight ways of reading, fifteen new windows on five other labelled sheets, and a rule written down first (0.005 better on average,
and better on four of five sheets). Only the four views met it, with 0.775 against 0.769, and nearly all of that came from two sheets. Then one
try on this benchmark. Adding reader v4, or averaging with our own sheet finder, did not meet the rule. His settings, and T. Ursin's, were chosen
partly on PHerc. 841, as both say. The rows of others are the numbers Y. Tang reports. This is one scroll and six small tiles.

## On a folded sheet

The winners of the PHerc. 358 First Letters Prize followed one crumpled sheet through a fold and [published the surface](https://github.com/l-pommeret/PHerc0358-first-letters)
(mesh X5c). We read the part with their four lines from raw crops with `--method grain`, and compared the result with their reader v3 map. Same reader (argus v3)
on their surface and in our crops:

| Part of the sheet | Area scored | On their surface (AUC) | Inside crops (AUC) | Grain within 30 degrees of the surface |
|---|---|---|---|---|
| Facing within 60 degrees of outward | 2.30 square cm | 0.997 | 0.981 | 97% |
| Steep, 60 to 120 degrees | 1.15 square cm | 0.992 | 0.950 | 96% |

The volume holds on where the sheet is steep. Telling each crop which side of the sheet faces out would raise the steep part to 0.968. **The strip does worse in the
fold:** started where the sheet has turned over, two strips had 63% and 82% of the compared pixels on the right sheet, against 86% and 92% from ordinary spots nearby.
The map is another model's answer, so these numbers show agreement and do not show that letters are right. Too little of the turned over part was read to score it.

## The reconstructions of December 2026

cropink reads the new scans (sharded zarr v3 with vc-delta3d) when you give `--volume` and `--centre`. Positions differ between the old and new scan of a scroll,
by up to about 70 slices, so convert points, traces and centre lines first, for example with [vctomo-align](https://github.com/AndreasHad04/vctomo-align).

Do they read better? Perhaps a little. Same spots, same labels, same reader, nothing retrained, on four sheets of PHerc. 1447 (two), 343 and 9B:

| Run | Windows | Mean gain in AUC | 95% range | Sheets better | Windows better |
|---|---|---|---|---|---|
| First | 48 | 0.0128 | -0.0006 to 0.0263 | 3 of 4 | 30 |
| Second, new spots only | 88 | 0.0101 | -0.0002 to 0.0209 | 4 of 4 | 58 |

Both runs **missed** the rule we wrote first, which asked for a range above zero. We call the gain small and unproven.

## The package itself, on a real scan

We ran this package on one full box of PHerc. 1447, 774 by 465 by 678 voxels, with argus v3. It took 360 cubes and
9.5 minutes on one Nvidia L4. No traced surface went into the reading.

Afterwards we looked the finished volume up along the traced surface of wrap 58. It had an answer for 96.7% of the usable
pixels, and scored **AUC 0.818** against the labels (475,710 pixels, 40% labelled ink).

![Labels above, cropink below](images/package_1447.jpg)

Labels above, cropink below, contrast stretched. The long diagonal stroke at right and several shorter ones land where
the label has them. Other strokes are faint or missing, and this patch is not readable as letters on its own.

![One slice of the scan with ink in red](images/package_slice.jpg)

One slice of the same box, ink in red. It follows the sheets, including sheets nobody has traced here. We have no labels for
those, so we cannot say how much of that red is right.

That run, and the two pictures, used what is now `--method sheets`, in an earlier setting that wrote ink within one voxel of the sheet. We changed it after testing
eight settings on ten small windows of five labelled sheets (PHerc. 1447 wraps 58 and 60, 343, 306B and 846B). Looked up exactly on
the traced surface, the mean AUC rose from 0.671 to 0.798. Four sheets gained 0.05 to 0.30 and PHerc. 343 lost 0.005. The strips
above do not use this step.

This is one patch, placed where wrap 58 has the most labelled ink. The check called the package from Python; the
command line below wraps the same functions.

## Use

You need Linux, git, an Nvidia card and Python 3.12 or 3.13. We tested these exact steps in an empty container with an L4 (Python 3.12):
setup took 94 seconds.

```bash
git clone https://github.com/keithgpembertonii/cropink && cd cropink
python -m venv env && . env/bin/activate
./setup.sh
cropink-strip --scroll PHerc1447 --point 13542 2467 3872 --out strip
```

`--scroll` finds the scan and the centre line by name, and the two networks are downloaded on first use. To use your own files, give
`--volume`, `--centre`, `--sheets` and `--reader` instead. For the big strip above add `--half 900 1100 --limit 700 --check`; it took 24
minutes on an L4.

A box instead of a strip, the one checked above:

```bash
cropink --scroll PHerc1447 --box 13128 13902 2377 2842 2758 3436 --out ink.npy
```

A range of slices, or a whole scroll, written block by block so that it can stop, resume and be shared between machines:

```bash
cropink-volume --scroll PHerc1447 --z 13920 14304 --out ink.zarr
cropink-volume --scroll PHerc1203 --top-third --part 1/4 --out ink.zarr
```

With `--method sheets` a real block of PHerc. 1447 agreed with the box reader (correlation 0.993 where both answer). At the speed we measured on
an L4, 2 seconds a cube with `--method grain`, a whole scroll takes many hours, so share it with `--part`. For a finished volume of PHerc. 1447 or 841 use Y. Tang's (see below).

Both commands find the sheets with `--method grain`, which needs no sheet model. `--method sheets` is our older way, through the organisers'
winding_surface_model_v3. `--fast` reads two views instead of four, which is Y. Tang's setting.

Repeat `--reader` to blend several readers. The output is a uint8 volume, 0 to 255, aligned with the box.

A strip writes `x.tif`, `y.tif`, `z.tif` and `meta.json` (one grid point every 20 voxels), and `papyrus.tif` and `ink.tif` at one pixel per voxel (with `--check` also `ink_reversed.tif`).

## How it works

A volume, with `--method grain`:

1. In each 256 voxel cube (2.2 to 2.4 mm) the structure tensor of the scan gives the direction the papyrus runs in.
2. A stack of surfaces, one every 4 voxels, follows that direction through the cube.
3. The reader sees 17 layers around each surface, in four views: as is, turned, mirrored, and both.
4. The answers go back to the voxels between the surfaces. Cubes overlap by half and are averaged with a fixed window.

The scroll's centre line is used only to tell the inner side of a sheet from the outer one.

A strip, or a volume with `--method sheets`:

1. The organisers' `winding_surface_model_v3` gives each 192 voxel cube a phase whose whole numbers are the sheets.
2. Each sheet is followed as a height map over a flat tile, up to 192 pixels wide.
3. The reader sees 17 layers across the sheet, in three passes with shifted depth and turned tiles.
4. For a volume, its answer is written back up to 8 voxels either side of the sheet, fading with distance. Overlapping cubes are averaged.

For a strip, step 2 starts from one sheet only. The next cube is centred on the sheet at the nearest gap. A new tile is kept when it
passes within 3.5 voxels of the sheet so far and agrees with it to 6 voxels where they overlap; otherwise the walk goes round it.

One fixed setting is used for every scroll. Each cube is processed on its own, using only its own voxels and the centre line.

## Tests

`python -m pytest` builds a made up scroll, paints ink on one sheet, and checks that it comes back there and on no other, that a strip
stays on its sheet, and that the saved surface faces the right way.

## Built on

Y. Tang's vesuvius-3d-ink (MIT, see `LICENSE.tang`), winding_surface_model_v3, the ink_9um network and villa (Vesuvius Challenge team), argus v3 (R. Conte), reader v3
(D. Russo), vesuvius-windsync (M. Yalcin), HercuLabels (Dreamskid) and the label authors named above, PHerc. 1447 labels
and surfaces (Y. Nader), centre lines (A. Drobkov, ericnyt). Scan data: Vesuvius Challenge open data, CC BY-NC 4.0; the
images here fall under that licence.

Code: MIT. `cropink/grain.py` is adapted from Y. Tang's `ink3d_lift.py`, also MIT.
