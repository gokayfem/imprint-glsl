# Imprint GLSL

Keep small type consistent on a moving product. Generate a blank product shot, design the label once, then project that same artwork onto the surface in every frame.

[![Three synchronized views of a red can showing the tracking grid, projected lettering and finished print](assets/projection.jpg)](https://raw.githubusercontent.com/gokayfem/imprint-glsl/main/assets/imprint.mp4)

**[Watch the 36.5-second film](https://raw.githubusercontent.com/gokayfem/imprint-glsl/main/assets/imprint.mp4)** · [Shot breakdown](docs/film.md) · [Fragment shader](src/print.glsl) · [Try your own artwork](#use-your-own-artwork)

The five examples include the original stills, blank videos, masks, reference maps, motion tracks and shader-rendered artwork. Rendering them runs locally without API keys, font downloads or generation calls.

## Render a shot

Tested with Python 3.12 on Apple silicon. Install FFmpeg with `libx264` and `ffprobe`. ModernGL needs an OpenGL 3.3 context or newer. On headless machines with a working EGL driver, try `GL_BACKEND=egl`.

```sh
git clone https://github.com/gokayfem/imprint-glsl.git
cd imprint-glsl
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/render.py --shots 1
```

Open `films/01-Riva.mp4`. To render all five and examine the small print, run

```sh
python src/render.py
python src/check.py
```

Open [Review.html](Review.html) locally after both commands finish. Press **B** to switch between the blank source and final print. Use the arrow keys to step through the shot and watch the magnified crop. The five videos are 1920 × 1440 at 24 fps, each five seconds long. The renderer upsamples the 960 × 720 source and shades the lettering at output resolution. Re-running it replaces the selected films.

| ID | Product | How placement is tracked | Detail to inspect |
| --- | --- | --- | --- |
| 1 | Riva · aluminum can | Side edges, rim curvature and rotation measured from condensation | Lot code |
| 2 | Veil · glass bottle | Glass edges measured near the silhouette and keyed front bevel | Volume |
| 3 | Relay · portable drive | Four screw centers and surface grain | Serial number |
| 4 | Nival · tapered tube | Side edges, seam, shoulder and rotation at four heights | Ingredients |
| 5 | Oru · paper carton | Front fold, outer edges and paper fibers | Origin |

## How it works

1. **Generate unprinted footage.** Nano Banana 3 supplies the stills and Muse Video 2 animates them. [Generation inputs](recipes/inputs.json) record the prompts and point coordinates. To reuse a recipe, supply the matching shot's still for `$still` or video for `$video`. In the maps stage, jobs 1–5 are surface normals and 6–10 are the corresponding depth maps. New generations require fresh tracking.
2. **Find the surface.** SAM 3.1 supplies one run-length encoded mask per frame. [track.py](src/track.py) fits each product’s motion across the whole shot to suppress jitter without delaying turns. On the can and tube, it also follows droplets along the long axis and around the surface. [surface_fit.py](src/surface_fit.py) measures the visible curves on the can and tube. The reference normal and depth estimates guide shading. The shader samples those estimates using the first frame's coordinates.
3. **Follow the surface texture.** [register.py](src/register.py) unwraps the blank footage and matches droplets, metal grain and paper fibers across frames. It fits one smooth correction across each face so the same physical detail maps to the same part of the design as the product moves. On the clear bottle, the tracker measures the glass edges directly because reflections can move independently of the glass.
4. **Build the print.** [designs.py](src/designs.py) defines the type and marks. Python reads font outlines and submits triangles. The [winding](src/winding.frag) and [resolve](src/resolve.frag) passes turn the shapes into coverage at eight samples per axis per design unit. The resulting print separations are cached in [dies](dies).
5. **Project and shade.** [print.glsl](src/print.glsl) maps each output pixel into label coordinates. It adjusts for curvature, roll and the measured surface motion, then samples four overlapping subpixel areas with texture gradients to reduce shimmer. It clips the print to the mask and blends it with the surface in linear light. Reflections and texture come from the moving plate. FFmpeg encodes the result and copies the example audio.

## Use your own artwork

This command places a transparent label on the drive using the same shader. Replace `assets/relay.png` with an 8-bit RGBA PNG to try a different design.

```sh
python src/pin.py --video plates/3.mp4 --track maps/3-track.json \
  --art assets/relay.png --out out/relay.mp4
```

For a new **flat face**, provide a constant-frame-rate clip and a corner track. Each quad lists the top left, top right, bottom right and bottom left corners in that order. Coordinates are input pixel centers, measured from the top left. Provide one quad per frame as a JSON array, or use a JSON object keyed by zero-based frame number.

```json
{
  "0":  [[180,320],[660,145],[760,400],[280,580]],
  "24": [[200,320],[680,145],[780,400],[300,580]]
}
```

This general-purpose command follows the supplied corners. The example-specific surface corrections run in `render.py`. The keyed form interpolates corners linearly and holds the nearest key outside that range. Use more keys for nonlinear motion. Optional inputs are `--mask` for a synchronized white-on-black subject video, `--normals` for a reference RGB normal map, `--depth` for a grayscale reference with white in the distance, and `--scale 2` for double resolution. Choose a fresh output filename.

For a **curved product**, start with the can or tube calibration. The supplied trackers use shot-specific features. A new object needs its own fit, particularly when the surface turns away from the camera or passes behind another object.

For an **already printed cylinder**, see the [label repair guide](docs/repair.md) and [source prompts](recipes/repair-prompts.md). The repair pass tracks existing print and fits new lettering between two curved banner lines. It requires a matching label calibration.

## Inspect and modify

```sh
python -m unittest discover -s tests
python src/render.py --shots 1 4 --frames 0 60 119 --debug 6
```

Find the PNGs in `cache/review`. Debug modes show projected coverage (1), normals (2), relative depth (3), mask (4), lighting (5) and the tracking grid (6). Omit `--debug` for the finished print.

- **Motion** — Run `python src/track.py`, `python src/surface_fit.py` and `python src/register.py` in that order to rebuild the example tracks, curvature and surface corrections. Rerun registration after changing the tracks or curvature.
- **Typography** — Edit [designs.py](src/designs.py) and run `python src/render.py --shots 1 --rebuild` to rebuild that design in memory. This optional path requires the local fonts listed in [outline.py](src/outline.py). Font files are excluded.
- **Print quality** — [check.py](src/check.py) decodes the finished films and samples one small line in product coordinates on every frame. It writes `proofs/Microprint.png` and `proofs/checks.json`. Correlation measures similarity to the supplied artwork. The RMS jerk of the projected line center measures changes in acceleration in output pixels per frame cubed. Compare this value between revisions of the same shot, since a fast turn also raises it. Neither measurement establishes physical registration independently of the track.
- **Surface slip** — On the four textured products, the check also matches patches in the blank footage 60 frames apart. The fit uses shorter intervals of 3, 13 and 25 frames. The report compares median displacement before and after registration in pixels of the unwrapped design. A moving droplet or changing reflection can still contribute to this measurement.

## Shader credits

Color transfer and luminance helpers come from [Shader Skills](https://github.com/gokayfem/shader-skills). The paper treatment adapts the noise functions and ink behavior of [GLSL Studies, print 04](https://github.com/gokayfem/glsl-studies/blob/main/print/lib/04_letterpress_impression_with_ink_squeeze.glsl). The [third-party notices](licenses) cover those contributions.

## Citation

If you use this repository in your work, please cite it using the BibTeX below or the [citation metadata](CITATION.cff). Please also cite any third-party work you use.

Repository maintained by [Gökay Aydoğan](https://www.researchgate.net/profile/Goekay-Aydogan-2) at [fal.ai](https://fal.ai) ([ORCID](https://orcid.org/0000-0002-2343-9433) · [gokay@fal.ai](mailto:gokay@fal.ai)).

<details>
<summary>📚 <i>BibTeX</i></summary>

```bibtex
@misc{aydogan2026imprintglsl,
  author       = {Gökay Aydoğan},
  title        = {{Imprint GLSL}},
  year         = {2026},
  howpublished = {\url{https://github.com/gokayfem/imprint-glsl}},
  note         = {GitHub repository, fal.ai},
  url          = {https://github.com/gokayfem/imprint-glsl}
}
```

</details>
