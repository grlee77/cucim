#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Basic tests of the cuslide2 plugin on synthetic TIFF files.

The images are written with tifffile, so no sample data has to be downloaded.
Each check runs in a fresh Python process with ``CUCIM_PLUGINS``
set to the discovered cuslide2 library.

The tests are skipped when the package has no cuslide2 plugin. If it is
present, it is expected to work: a missing nvImageCodec, nvJPEG2000 or nvTIFF
library is a failure, not a reason to skip.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
imagecodecs = pytest.importorskip("imagecodecs")

TILE = 128
SHAPE = (512, 640, 3)  # (height, width, channels) of the base level


def _find_cuslide2_plugin():
    from cucim.clara import _get_plugin_root

    # Pip stages plugins next to the extension. Conda installs them with
    # libcucim under the environment's lib directory.
    for directory in (Path(_get_plugin_root()), Path(sys.prefix) / "lib"):
        plugins = sorted(directory.glob("cucim.kit.cuslide2@*.so"))
        if plugins:
            assert len(plugins) == 1, (
                f"Expected one cuslide2 plugin, found {plugins}"
            )
            return plugins[0].absolute()
    return None


_CUSLIDE2_PLUGIN = _find_cuslide2_plugin()
pytestmark = pytest.mark.skipif(
    _CUSLIDE2_PLUGIN is None, reason="cucim.kit.cuslide2 is not installed"
)


def _cuslide2_env():
    return dict(os.environ, CUCIM_PLUGINS=str(_CUSLIDE2_PLUGIN))


def _make_image(shape=SHAPE):
    """A smooth, non-constant image (lossy codecs keep it within a few levels)."""
    h, w, c = shape
    y, x = np.mgrid[:h, :w]
    chans = [
        128 + 100 * np.sin(x / 37.0 + k) * np.cos(y / 53.0 - k)
        for k in range(c)
    ]
    return np.clip(np.stack(chans, axis=-1), 0, 255).astype(np.uint8)


def _write_pyramid(path, image, compression, compressionargs=None, n_levels=3):
    """Write a tiled, pyramidal (one reduced-resolution IFD per level) RGB TIFF."""
    with tifffile.TiffWriter(path) as tif:
        for level in range(n_levels):
            data = image[:: 2**level, :: 2**level]
            tif.write(
                data,
                photometric="rgb",
                tile=(TILE, TILE),
                compression=compression,
                compressionargs=compressionargs,
                subfiletype=0 if level == 0 else 1,
            )


# (id, compression, compressionargs, max mean absolute error)
CODECS = [
    ("deflate", "adobe_deflate", None, 0),
    ("lzw", "lzw", None, 0),
    ("jpeg", "jpeg", {"level": 95}, 4),
    ("jpeg2000", "jpeg2000", {"level": 0}, 1),
]

_CHECK = textwrap.dedent(
    """
    import json, sys
    import numpy as np
    from cucim import CuImage

    path = sys.argv[1]
    img = CuImage(path)
    res = img.resolutions
    out = {
        "level_count": res["level_count"],
        "level_dimensions": [list(d) for d in res["level_dimensions"]],
        "level_tile_sizes": [list(d) for d in res["level_tile_sizes"]],
        "regions": {},
    }
    for device in ("cpu", "cuda"):
        region = img.read_region((100, 70), (200, 150), level=0, device=device)
        if device == "cuda":
            import cupy as cp
            arr = cp.asnumpy(cp.asarray(region))
        else:
            arr = np.asarray(region)
        out["regions"][device] = arr.tolist()
    print("RESULT" + json.dumps(out))
    """
)


def _run_cuslide2(path, check=_CHECK, *args):
    proc = subprocess.run(
        [sys.executable, "-c", check, str(path), *args],
        env=_cuslide2_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")]
    assert lines, proc.stdout[-2000:] + proc.stderr[-2000:]
    return json.loads(lines[-1][len("RESULT") :])


@pytest.mark.parametrize(
    "compression,compressionargs,max_mae",
    [c[1:] for c in CODECS],
    ids=[c[0] for c in CODECS],
)
def test_cuslide2_reads_synthetic_pyramid(
    tmp_path, compression, compressionargs, max_mae
):
    image = _make_image()
    path = tmp_path / "pyramid.tif"
    _write_pyramid(path, image, compression, compressionargs)

    result = _run_cuslide2(path)

    # The pyramid, with the tile size of each level (not zeros: the tile size
    # is only known when the TIFF tags were read).
    assert result["level_count"] == 3
    assert result["level_dimensions"] == [
        [image.shape[1] // 2**k, image.shape[0] // 2**k] for k in range(3)
    ]
    assert result["level_tile_sizes"] == [[TILE, TILE]] * 3

    # The pixels, on the CPU and on the GPU. A decoder that is not available
    # must not give an all-zero region without an error.
    expected = image[70:220, 100:300]
    for device, region in result["regions"].items():
        region = np.asarray(region)
        assert region.shape == expected.shape, device
        assert region.any(), f"all-zero region returned on {device}"
        mae = np.abs(region.astype(int) - expected.astype(int)).mean()
        assert mae <= max_mae, (device, mae)


@pytest.mark.parametrize(
    "idle_limit,workers",
    [(None, 4), ("0", 4), ("1", 4), ("8", 8)],
    ids=["default", "no-reuse", "one-idle", "eight-idle"],
)
def test_cuslide2_reads_philips_macro(
    tmp_path, monkeypatch, idle_limit, workers
):
    if idle_limit is None:
        monkeypatch.delenv("CUCIM_MAX_IDLE_ASSOCIATED_DECODERS", raising=False)
    else:
        monkeypatch.setenv("CUCIM_MAX_IDLE_ASSOCIATED_DECODERS", idle_limit)

    path = tmp_path / "philips.tiff"
    other_path = tmp_path / "other-philips.tiff"
    description = """
    <DataObject ObjectType="DPUfsImport">
      <Attribute Name="PIM_DP_SCANNED_IMAGES">
        <Array>
          <DataObject>
            <Attribute Name="PIM_DP_IMAGE_TYPE">WSI</Attribute>
            <Attribute Name="PIIM_PIXEL_DATA_REPRESENTATION_SEQUENCE">
              <Array>
                <DataObject>
                  <Attribute Name="DICOM_PIXEL_SPACING">"0.001" "0.001"</Attribute>
                </DataObject>
              </Array>
            </Attribute>
          </DataObject>
        </Array>
      </Attribute>
    </DataObject>
    """
    macro = _make_image((73, 96, 3))
    rows_per_strip = 32
    expected = []
    base_image = _make_image()
    for slide, pixels in ((path, macro), (other_path, 255 - macro)):
        with tifffile.TiffWriter(slide) as tif:
            tif.write(
                base_image,
                tile=(TILE, TILE),
                photometric="rgb",
                description=description,
                software="Philips",
                metadata=None,
            )
            tif.write(
                pixels,
                rowsperstrip=rows_per_strip,
                photometric="rgb",
                compression="jpeg",
                compressionargs={"level": 95},
                description="Macro",
                metadata=None,
            )

        with tifffile.TiffFile(slide) as tif:
            page = tif.pages[1]
            assert len(page.dataoffsets) == 3
            expected.append(page.asarray())

    check = textwrap.dedent(
        """
        import json, sys
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        import numpy as np
        from cucim import CuImage

        workers = int(sys.argv[3])
        barrier = Barrier(workers)

        def read_macro(image):
            barrier.wait()
            macro = image.associated_image("macro")
            pixels = np.asarray(macro)
            assert macro.dims == "YXC"
            assert tuple(macro.shape) == pixels.shape
            assert pixels.dtype == np.uint8
            return pixels.copy()

        results = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for path in (sys.argv[1], sys.argv[2], sys.argv[1]):
                with CuImage(path) as image:
                    assert image.associated_images == {"macro"}
                    assert image.resolutions["level_count"] == 1
                    pixels, *others = pool.map(read_macro, [image] * workers)
                    for other in others:
                        np.testing.assert_array_equal(pixels, other)
                    results.append(pixels.tolist())
        print("RESULT" + json.dumps(results))
        """
    )
    results = _run_cuslide2(path, check, str(other_path), str(workers))
    for result, reference in zip(
        results, (*expected, expected[0]), strict=True
    ):
        actual = np.asarray(result)
        assert actual.shape == reference.shape
        for start in range(0, reference.shape[0], rows_per_strip):
            strip = slice(start, start + rows_per_strip)
            error = np.abs(actual[strip] - reference[strip])
            assert error.mean() <= 2


_CHECK_READ = textwrap.dedent(
    """
    import json, sys
    import cupy as cp
    import numpy as np
    from cucim import CuImage

    batch_size = int(sys.argv[2])
    locations = [(20 + i, 30 + i) for i in range(batch_size + 1)]
    size = (16, 16)
    out = {}
    for device in ("cpu", "cuda"):
        for mode in ("direct", "cached", "batch"):
            CuImage.cache("per_process" if mode == "cached" else "nocache",
                          memory_capacity=16)
            img = CuImage(sys.argv[1])
            key = f"{mode}-{device}"
            try:
                if mode == "batch":
                    # Destroy a prefetched reader without consuming its first batch.
                    pending = img.read_region(locations, size, device=device,
                                              num_workers=1, batch_size=batch_size)
                    del pending
                    reader = img.read_region(locations, size, device=device,
                                             num_workers=1, batch_size=batch_size)
                    arrays = [cp.asnumpy(cp.asarray(batch)) if device == "cuda"
                              else np.array(batch) for batch in reader]
                    region = np.concatenate(arrays)
                else:
                    region = img.read_region(locations[0], size, device=device)
                    region = cp.asnumpy(cp.asarray(region)) if device == "cuda" else np.asarray(region)
            except RuntimeError as e:
                out[key] = {"error": str(e)}
                continue
            out[key] = {"region": region.tolist()}
    print("RESULT" + json.dumps(out))
    """
)


def _assert_read_pixels(key, outcome, image, batch_size, tolerance):
    expected = image[30:46, 20:36]
    if key.startswith("batch"):
        expected = np.stack(
            [
                image[30 + i : 46 + i, 20 + i : 36 + i]
                for i in range(batch_size + 1)
            ]
        )
    region = np.asarray(outcome["region"])
    assert region.shape == expected.shape, key
    mae = np.abs(region.astype(int) - expected.astype(int)).mean()
    assert region.any() and mae <= tolerance, (
        f"{key}: region is blank or wrong (mean abs error {mae})"
    )


@pytest.mark.parametrize(
    "compression",
    [33003, 33005, 34712],
    ids=["aperio_33003", "aperio_33005", "jpeg2000_34712"],
)
@pytest.mark.parametrize("filename", ["jpeg2000.tif", "sample.svs", "JP2K.svs"])
def test_cuslide2_jpeg2000_is_decoded_or_an_error(
    tmp_path, compression, filename
):
    """A JPEG 2000 TIFF is decoded correctly or the read raises an error.

    If the nvJPEG2000 or nvTIFF library cannot be loaded, nvImageCodec falls
    back to CPU decoders that cannot decode JPEG 2000 in TIFF but report
    success. The plugin must not return an all-zero region then.
    """
    image = _make_image((256, 320, 3))
    path = tmp_path / filename
    tifffile.imwrite(
        path,
        image,
        photometric="rgb",
        tile=(TILE, TILE),
        compression=compression,
    )

    result = _run_cuslide2(path, _CHECK_READ, "2")
    for key, outcome in result.items():
        if "error" in outcome:
            assert "nvImageCodec" in outcome["error"], outcome["error"]
        else:
            _assert_read_pixels(key, outcome, image, batch_size=2, tolerance=1)


@pytest.mark.parametrize("batch_size", [2, 65])
def test_cuslide2_cached_and_batched_deflate(tmp_path, batch_size):
    image = _make_image((256, 320, 3))
    path = tmp_path / "deflate.tif"
    _write_pyramid(path, image, "adobe_deflate", n_levels=1)

    result = _run_cuslide2(path, _CHECK_READ, str(batch_size))
    for key, outcome in result.items():
        assert "error" not in outcome, (key, outcome)
        _assert_read_pixels(key, outcome, image, batch_size, tolerance=0)
