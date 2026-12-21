# Repair an existing label

Use this pass for a short, continuous view of an upright, front-facing cylinder. It replaces lettering between two curved lines and selected areas of smaller print. The central mark supplies tracking features and stays in the source footage.

The supplied calibration expects a blue band with two fine gold lines, a central red mark, a warm lower edge and a green panel on the lower right. Other layouts need changes to the tracker and shader. Start with a shot in which the full label stays visible. Large turns, occlusions and cuts can break tracking.

## Run a shot

Use the [renderer setup](../README.md#render-a-shot). To try a synthetic moving target, run `python recipes/repair_demo.py out/example` with a new directory. For your own footage, use the [shot prompts](../recipes/repair-prompts.md) and prepare the artwork below.

```sh
python src/repair.py \
  --video out/example/plate.mp4 --wrap out/example/wrap.png \
  --tag out/example/tag.png --panel out/example/panel.png \
  --ends out/example/ends.png --out out/example/repaired.mp4
```

The command writes a silent H.264 video at twice the input width and height and a matching JSON file with poses and registration coefficients. Choose unused output names. Use constant frame rate footage and at least four frames. The solver holds the selected frames in memory.

- Use `--start 12 --count 24` to select 24 frames starting at zero-based frame 12.
- Use `--crop X Y W H` in input pixels to isolate the cylinder. The crop becomes the output framing.
- Use a fresh output for each diagnostic. Mode `--debug 1` shows replacement coverage, `--debug 5` shows exposure in red and absolute registration offsets in green and blue, and `--debug 6` draws the surface grid.

## Prepare the artwork

Use opaque RGB images. Coordinates start at the top left. The dimensions below describe the example sampling windows in [repair.glsl](../src/repair.glsl).

| Input | Size in pixels | Placement |
| --- | --- | --- |
| Wrap | 1920 × 1080 | Front view of the artwork already curved around the cylinder. Center it at x ≈ 976 with the label spanning y ≈ 58–1033 along the axis. Place pale or gold type on blue at x ≈ 687–1253, y ≈ 81–146 at center, following the band. Include the caption and lower print. |
| Tag | 342 × 204 | Light lettering on red. Center the lettering around y = 110 at x = 96, rising to y = 91 at x = 292. The shader reads the green channel. |
| Panel | 702 × 450 | Light lettering on green. Start near x = 131, y = 129, spanning about 495 pixels across and 240 down. The shader reads the red channel. |
| Ends | Any size | Two independent coverage masks packed into one image. Use red for the left end and green for the right. Each channel spans the full image with black for paper and full intensity for ink. Leave a black margin. |

To build the ends from one short line on the left and three on the right, use the optional outline helper. It uses the existing macOS Avenir Next Condensed font lookup. You can also draw the masks directly.

```sh
python src/repair_ends.py --left A --right ONE TWO III --out out/custom/ends.png
```

## Adapt the calibration

1. In [repair.py](../src/repair.py), adjust the color tests and relative widths in `measure`. The red mark spans about 1.42 radii and the green panel spans 0.89 radii. The fit uses the top and bottom curves and a shared aspect ratio across frames to suppress width jitter.
2. Set the stable regions in `register_print` and `preserve_contact` around high-contrast details that survive every frame. The first pass matches a 400 × 480 front view across several frame intervals. The second restores rapid translation, scale and roll from adjacent frames. Check the grid against fixed print details at direction changes.
3. Set the two search heights in `gold_rules` to the line positions as fractions of label height. The defaults are 0.022 and 0.088. The fit follows each line separately in camera pixels. It smooths tilt and curvature while retaining vertical movement. Check both ends and the center during zooms.
4. Update the wrap coordinates, coverage windows and `smallPrint` in the shader. The main title samples the space between the two measured lines. Keep the coverage away from the original borders and check for old lettering showing through.
