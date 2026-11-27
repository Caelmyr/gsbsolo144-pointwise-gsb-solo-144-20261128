# ThermoDesk

ThermoDesk is a local radiometric inspection workspace for the walls, windows, and heated surfaces of a building. It keeps raw detector support separate from interpreted temperatures and saves findings with their original measurement settings and capture hashes.

## Start

Run Docker Compose from this directory.

~~~sh
docker compose up --build -d
docker compose ps
~~~

Open http://127.0.0.1:8177. Use THERMODESK_PORT to select another host port. The named volume contains the SQLite survey index and its evidence blobs. To stop the application without removing the saved surveys, run docker compose down. Install the pinned dependencies from requirements.lock under Python 3.11 and run python -m thermodesk.web for a local startup. THERMODESK_DATA, THERMODESK_PORT and THERMODESK_BIND select that local process's data directory and address.

If network access is unavailable, place matching Python 3.11 wheels under .wheelhouse before building. The supplied lock is for Python 3.11. For a machine whose Docker builder cannot resolve the already-cached base image through the registry, DOCKER_BUILDKIT=0 docker compose build can use a locally downloaded python:3.11-slim.

## First inspection

1. Open the synthetic West stairwell training survey. It contains six software-generated 16-bit thermal captures simulated from a stairwell, with an aligned visible rendering and known detector artefacts. It is an exercise, not observed building data.
2. Select a capture and use the view controls for interpreted surface temperature, apparent detector temperature, registered visible image, or a thermal/visible overlay. Click a pixel to inspect local temperature, or save a spot reading.
3. Pick a measurement. The image accepts a polygon for an area or ordered marks for a profile. Where needed, choose comparative frames and set the physical parameters. Preview the reading, then save the finding. A saved Contact group calibration can then be selected on a later Contact meter check; leaving the choice empty keeps the ordinary single-patch check.
4. In Saved findings, select a result and review its measurements. Verify, request a retake, rerun from original captures, or download an annotated plate, a table, or the numeric grid. In Exchange, build a checked ZIP or print a PDF field sheet. A received bundle with its original planes can be restored as a separate survey.

## Image operations

| Workbench group | Typical inspection steps |
| --- | --- |
| Measurement | Read temperature and its area distribution, inspect physical support margin, follow a volume's exposed section along a polyline, or map supported isotherm paths. |
| Capture quality | Inspect detector stripes, missing lines and isolated faults, check contact thermometry, qualify an IR window, and compare resolution, focus, calibration and false color. |
| Contact group calibration | Fit the camera's offered emissivity/reflected settings and one shared contact-meter zero across three or four patches. One setting and one zero must explain the whole group; when the full group conflicts, at most one patch is set aside, and a span-versus-reading-error trade-off names the patch each priority would drop. |
| Compare captures | Compare aligned surface temperatures or outline the warp, overlay visible edges and measured temperature, or inspect positioned facade tile overlaps. |
| Envelope | Measure condensation margin and winter surface factor, trace cold bridges, locate hot or cold components, estimate indoor exchange, and test uneven heater zones. |
| Timed survey | Compare supported capture series, look for persistent local cooling, and fit a temperature decay using the original timestamps. |

Uploads use single-channel unsigned 16-bit PNG or TIFF, a chosen conversion scale and offset, and optionally a same-grid support mask and visible image. Values of zero or 65535 are treated as missing/saturated. The calibrated range and projection assumptions must reflect the camera's real configuration. A single image is capped at 750,000 detector pixels (maximum dimension 1,024); fitting, archive and export operations have narrower checks where applicable.

Temperature factors, steady-state surface exchange and moisture projections describe available field evidence. They are not whole-building heat-loss ratings or direct moisture measurements. Acquisition metadata and frame support, rather than the display palette, determine physical values. Reported geometric areas assume the entered uniform scale applies to the measured plane. Use the visible view or source archive for cross-checking.

For material-specific zones and adjacent tile assembly, open Additional parameters and supply the listed JSON geometry. A capture batch uses captures.json plus the images it lists. The intake preview shows decoded image sizes and supported samples before a group is imported.
