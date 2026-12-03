# Preliminary Anti-Collision Tool — Multi-well

Preliminary engineering screen for several wells at once. Upload every well in one workbook, calculate the trajectories, choose the subject well and its offsets, then run the separation-factor screen. Edit any well and screen it again. The PDF covers only the subject well and the offsets you selected.

This is a preliminary assessment. It does not replace a detailed directional-drilling anti-collision analysis.

## Flow

1. **Upload all wells** in one Excel file. Use **Download Excel Template** for the blank sheets.
2. **Calculate all well trajectories.** Every survey is run with the minimum-curvature method.
3. **Choose the subject well** and its **offset wells**. The two selectors sit side by side. Under the subject well, Well Summary shows that well's TD (MD and TVD) and its maximum inclination, using the updated trajectory after an edit. Offsets default to every other uploaded well. Search filters the offset list by name. **Select All** and **Deselect All** change only the names that match the search; selections hidden by the search stay as they are. The subject well is never an offset.
4. **Run anti-collision** for that subject well against the chosen offsets. Uncertainty, separation factor, ellipses, and the CtC / SF plots are the same screen as before. In those plots, **New Well** means the subject well.
5. **Edit a well** sits directly under **Run Anti-Collision Analysis**, and only after that run has succeeded. Until then the editor is hidden. Pick a well, change its surface point, target, and design parameters, then **Recalculate this well**. The editor stays open so you can run anti-collision again. It hides if you upload wells again or change the subject or offset selection. **Restore uploaded version** puts the original survey back. The default uncertainty is 15 m / 1000 m MD in azimuth and 10 m / 1000 m MD in inclination for both the subject well and the offset wells. A saved-work file keeps the rates stored in that file. The report defaults are client Geo Dipa Energi and report number 1, unless the saved file or the form says otherwise.
6. **Download surveys for all wells.** Edited wells are written from their updated trajectory. The workbook can be uploaded again in step 1.
7. **Generate the PDF** after a screen. It includes the subject well and the selected offsets only.

**Download work** saves the session as JSON (version 2). **Upload previous work** restores it. A version 1 file from the single-well tool still loads: its offset wells and its new-well design or survey become wells in this flow.

## Excel format

Same columns as the original offset-well upload.

| Sheet | Columns | Role |
| --- | --- | --- |
| `Well_Header` | Well, X, Y, Z | X is Easting (m), Y is Northing (m), Z is surface elevation (mASL) |
| `Survey` | Well, MD, Inclination, Azimuth | Minimum-curvature input. One block of stations per well |

The downloadable template has only those two sheets. If an older workbook still contains a `Design` sheet, upload ignores it and does not fail. A `Summary` sheet, written when you download all surveys, is for review and is also ignored on upload.

J-type, S-type, and nudge paths are set in **Edit a well**, not in the workbook. `Ground` + `Rig` there is the RKB elevation. Header Z is the surface elevation used for an uploaded survey.

A sample workbook is in `sample_data/multiwell_sample.xlsx` (four surveyed wells: OFFSET-1, OFFSET-2, SUBJECT-J, and WELL-S).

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
