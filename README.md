# Preliminary Anti-Collision Tool — Multi-well

Preliminary engineering screen for several wells at once. Upload every well in one workbook, calculate the trajectories, choose the subject well and its offsets, then run the separation-factor screen. Edit any well and screen it again. The PDF covers only the subject well and the offsets you selected.

This is a preliminary assessment. It does not replace a detailed directional-drilling anti-collision analysis.

## Flow

1. **Upload all wells** in one Excel file. Use **Download Excel Template** for the blank sheets.
2. **Calculate all well trajectories.** Every survey is run with the minimum-curvature method. A well that has a Design row is planned as a J-type or S-type instead, including a nudge when that row asks for one.
3. **Choose the subject well** and its **offset wells**. Offsets default to every other uploaded well. Change the selection any time.
4. **Run anti-collision** for that subject well against the chosen offsets. Uncertainty, separation factor, ellipses, and the CtC / SF plots are the same screen as before. In those plots, **New Well** means the subject well.
5. **Edit a well** when you want a new trajectory. Pick the well, change its surface point, target, and design parameters, then **Recalculate this well**. The new path is stored as that well's updated version. Run anti-collision again to use it. **Restore uploaded version** puts the original survey or design back.
6. **Download surveys for all wells.** Edited wells are written from their updated trajectory. The workbook can be uploaded again in step 1.
7. **Generate the PDF** after a screen. It includes the subject well and the selected offsets only.

**Download work** saves the session as JSON (version 2). **Upload previous work** restores it. A version 1 file from the single-well tool still loads: its offset wells and its new-well design or survey become wells in this flow.

## Excel format

Same columns as the original offset-well upload.

| Sheet | Columns | Role |
| --- | --- | --- |
| `Well_Header` | Well, X, Y, Z | X is Easting (m), Y is Northing (m), Z is surface elevation (mASL) |
| `Survey` | Well, MD, Inclination, Azimuth | Minimum-curvature input. One block of stations per well |
| `Design` | optional | Plans that well. If a well is listed here, the design is used instead of its survey |
| `Summary` | written on download | Review only. Ignored on upload |

Design columns:

`Well`, `Profile` (`J-Type` or `S-Type`), `Ground`, `Rig`, `Target_N`, `Target_E`, `Target_Z`, `Method`, `KOP`, `Inclination`, `BUR`, `DOR`, `Final_Inc`, `Nudge`, `Nudge_MD`, `Nudge_Azi`, `Nudge_Inc`, `Nudge_BUR`, `TD_Mode`, `Custom_TD`.

`Method` is `KOP + Inclination`, `KOP + BUR`, or `Inclination + BUR`. Leave the value that method solves blank. S-type also needs `DOR` and `Final_Inc` (inclination after the drop; `0` lands vertically). `Nudge` is `Yes` or `No`. `TD_Mode` is `Automatic` or `Custom`.

`Ground` + `Rig` is the RKB elevation used as the TVD datum. If Ground is blank, header Z is used and rig elevation is 0.

A sample workbook is in `sample_data/multiwell_sample.xlsx` (two surveyed offsets, one J-type subject, one S-type well).

## What the screen still does

- Trajectories use minimum curvature. J-type is build-and-hold. S-type is build, hold, and drop. A nudge is a shallow build before the main design, and the main KOP stays below the nudge.
- Positional uncertainty is a rate in m / 1000 m MD.
- Common-TVDSS screening is every 5 m, starting 25 m below the highest surface.
- CtC and SF plots mark the global minimum.
- The PDF cover has no header or footer. Later pages use the left header `Preliminary Anti Collision Assessment` and the Rigsis logo. The footer has the report date on the left and `Page X of Y` on the right.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` and `runtime.txt` are pinned for Streamlit Community Cloud. Do not add a `packages.txt`.
