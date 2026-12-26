# Ray tracing and path tracing benchmark

`RTPTBenchmark.atomicproject` is a small test scene: 61 mesh objects, 83,944 triangles, 31 materials and three named
cameras. `Overview` shows the whole composition, `Materials` a closer view of the four textured material sets, and
`Glass` clear, rough and tinted spheres behind a thin pane.

## Textures

The scene reads sixteen 1K maps from [Poly Haven](https://polyhaven.com) under [CC0 1.0](https://polyhaven.com/license):

- [Wood Floor Deck](https://polyhaven.com/a/wood_floor_deck)
- [Brick Wall 001](https://polyhaven.com/a/brick_wall_001)
- [Rusty Metal 02](https://polyhaven.com/a/rusty_metal_02)
- [Fabric Pattern 07](https://polyhaven.com/a/fabric_pattern_07), color variant `col_2`

They take 36 MB, so they are not in the repository. Download them once:

```sh
python3 Fixtures/fetch_rtpt_assets.py
```

Every file is pinned by address and SHA-256 in `PROVENANCE.json`. Add `--verify-only` to check without downloading.

## Reading the results

- Raster and path-traced images need not match: the two emissive panels light the scene only in the path tracer.
- `RTPTBenchmarkCaptureTests` saves images of a moving camera or object. It is skipped unless its environment variables
  are set, and its runs say nothing about frame rate, because every frame is read back.
- `atomic-render-lab` renders the scene from the command line and measures cadence in a visible window.
