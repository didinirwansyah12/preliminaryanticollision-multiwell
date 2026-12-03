"""Multi-well workbook, design records, and saved-session conversion.

The Excel contract matches the original offset-well upload:

* ``Well_Header`` — Well, X (easting, m), Y (northing, m), Z (surface elevation, mASL)
* ``Survey`` — Well, MD, Inclination, Azimuth

Initial upload uses those two sheets only. A ``Design`` sheet in an older
workbook is ignored. A ``Summary`` sheet is written on download for review
and is ignored on upload. J-type, S-type, and nudge designs are edited in
the app, then stored as survey stations.
"""

from __future__ import annotations

import io
import math

import pandas as pd

from trajectory import (
    calculate_all_wells,
    load_design_well,
    phase2_summary_from_frame,
    plan_well_design,
    trajectory_frame_from_detailed,
    trajectory_geometry,
)


_DESIGN_ALIASES = {
    "well": "well",
    "profile": "profile",
    "ground": "ground",
    "ground_level": "ground",
    "rig": "rig",
    "rig_elevation": "rig",
    "target_n": "target_n",
    "target_northing": "target_n",
    "target_e": "target_e",
    "target_easting": "target_e",
    "target_z": "target_z",
    "target_depth": "target_z",
    "target_tvdss": "target_z",
    "method": "method",
    "calculation_method": "method",
    "kop": "kop",
    "inclination": "inclination",
    "hold_inclination": "inclination",
    "target_inclination": "inclination",
    "inc": "inclination",
    "bur": "bur",
    "dor": "dor",
    "drop_rate": "dor",
    "final_inc": "final_inc",
    "final_inclination": "final_inc",
    "nudge": "nudge",
    "nudge_md": "nudge_md",
    "nudge_start": "nudge_md",
    "nudge_azi": "nudge_azi",
    "nudge_azimuth": "nudge_azi",
    "nudge_inc": "nudge_inc",
    "nudge_inclination": "nudge_inc",
    "nudge_bur": "nudge_bur",
    "td_mode": "td_mode",
    "custom_td": "custom_td",
}


def frame_to_jsonable(df):
    if df is None:
        return None
    clean = df.copy()
    records = clean.astype(object).where(pd.notnull(clean), None).to_dict(orient="list")
    return {"columns": list(clean.columns), "data": _plain_json(records)}


def frame_from_jsonable(payload):
    if not payload:
        return None
    return pd.DataFrame(payload.get("data") or {}, columns=payload.get("columns"))


def _plain_json(value):
    if isinstance(value, dict):
        return {str(k): _plain_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(v) for v in value]
    if hasattr(value, "item") and callable(value.item) and not isinstance(value, (bytes, str)):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _norm_columns(df):
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def _alias_columns(df):
    renamed = {}
    for column in df.columns:
        key = str(column).strip().lower().replace("(", " ").replace(")", " ")
        key = "_".join(key.replace("-", " ").split())
        renamed[column] = _DESIGN_ALIASES.get(key, key)
    return df.rename(columns=renamed)


def _blank(value):
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except TypeError:
        pass
    return str(value).strip() == ""


def _num(value, default=None):
    if _blank(value):
        return default
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected a number, got {value!r}.") from exc


def _truthy(value):
    if _blank(value):
        return False
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) != 0.0
    return str(value).strip().lower() in {"1", "y", "yes", "true", "t"}


def _read_sheet(source, sheet_name):
    try:
        frame = pd.read_excel(source, sheet_name=sheet_name)
    except ValueError as exc:
        if "not found" in str(exc).lower() or "worksheet" in str(exc).lower():
            return None
        raise
    except Exception as exc:
        message = str(exc).lower()
        if "worksheet" in message or "sheet" in message and "not found" in message:
            return None
        raise
    return _norm_columns(frame)


def read_workbook(source):
    """Return ``(header, survey, None)`` from an offset-well workbook.

    A ``Design`` sheet is not part of the input. If an older file still has
    one, it is left unread so a missing or unusual sheet cannot fail the upload.
    """
    header = _read_sheet(source, "Well_Header")
    survey = _read_sheet(source, "Survey")
    if header is None:
        raise ValueError("Workbook is missing the Well_Header sheet.")
    missing = [c for c in ("Well", "X", "Y", "Z") if c not in header.columns]
    if missing:
        raise ValueError("Well_Header is missing column(s): " + ", ".join(missing))
    header = header.dropna(subset=["Well"]).copy()
    header["Well"] = header["Well"].astype(str).str.strip()
    header = header[header["Well"] != ""].drop_duplicates(subset=["Well"], keep="first")
    if survey is not None:
        missing = [c for c in ("Well", "MD", "Inclination", "Azimuth") if c not in survey.columns]
        if missing:
            raise ValueError("Survey is missing column(s): " + ", ".join(missing))
        survey = survey.dropna(subset=["Well"]).copy()
        survey["Well"] = survey["Well"].astype(str).str.strip()
    return header, survey, None


def template_bytes():
    """Blank workbook with the header and survey sheets."""
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        pd.DataFrame(columns=["Well", "X", "Y", "Z"]).to_excel(writer, sheet_name="Well_Header", index=False)
        pd.DataFrame(columns=["Well", "MD", "Inclination", "Azimuth"]).to_excel(writer, sheet_name="Survey", index=False)
        from openpyxl.styles import Font
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
            for column_cells in ws.columns:
                width = max(len(str(cell.value or "")) for cell in column_cells)
                ws.column_dimensions[column_cells[0].column_letter].width = max(12, width + 3)
    bio.seek(0)
    return bio.getvalue()


def _header_map(header):
    rows = {}
    for _, row in header.iterrows():
        rows[str(row["Well"]).strip()] = row
    return rows


def _survey_names(survey):
    if survey is None or survey.empty:
        return []
    return list(dict.fromkeys(survey["Well"].astype(str).str.strip().tolist()))


def _design_names(design):
    if design is None or design.empty:
        return []
    return list(dict.fromkeys(design["well"].astype(str).str.strip().tolist()))


def spec_from_design_row(row, header_row=None):
    """Build a design spec from one Design-sheet row."""
    profile = str(row.get("profile") or "J-Type").strip()
    profile = "S-Type" if profile.lower().startswith("s") else "J-Type"
    method = str(row.get("method") or "KOP + Inclination").strip()
    allowed = {"KOP + Inclination", "KOP + BUR", "Inclination + BUR"}
    if method not in allowed:
        raise ValueError(
            f"Design method {method!r} is not one of: " + ", ".join(sorted(allowed))
        )
    ground = _num(row.get("ground"), None)
    rig = _num(row.get("rig"), 0.0)
    if ground is None:
        if header_row is None:
            raise ValueError("Design row needs Ground, or a Well_Header Z, for the surface elevation.")
        ground = float(header_row["Z"])
        rig = 0.0
    surface_e = _num(row.get("surface_e"), None)
    surface_n = _num(row.get("surface_n"), None)
    if surface_e is None or surface_n is None:
        if header_row is None:
            raise ValueError("Design row needs a Well_Header X/Y surface location.")
        surface_e = float(header_row["X"])
        surface_n = float(header_row["Y"])
    td_mode = str(row.get("td_mode") or "Automatic").strip()
    if td_mode.lower().startswith("custom"):
        td_mode = "Custom"
    else:
        td_mode = "Automatic"
    spec = {
        "profile": profile,
        "surface_n": float(surface_n),
        "surface_e": float(surface_e),
        "ground": float(ground),
        "rig": float(rig),
        "target_n": _num(row.get("target_n")),
        "target_e": _num(row.get("target_e")),
        "target_z": _num(row.get("target_z")),
        "method": method,
        "kop": _num(row.get("kop")),
        "inc": _num(row.get("inclination")),
        "bur": _num(row.get("bur")),
        "dor": _num(row.get("dor"), 2.0 if profile == "S-Type" else None),
        "final_inc": _num(row.get("final_inc"), 0.0 if profile == "S-Type" else None),
        "nudge": _truthy(row.get("nudge")),
        "nudge_start": _num(row.get("nudge_md"), 200.0),
        "nudge_azi": _num(row.get("nudge_azi"), 35.0),
        "nudge_inc": _num(row.get("nudge_inc"), 8.0),
        "nudge_bur": _num(row.get("nudge_bur"), 2.0),
        "td_mode": td_mode,
        "custom_td": _num(row.get("custom_td")),
    }
    for key, label in (("target_n", "Target_N"), ("target_e", "Target_E"), ("target_z", "Target_Z")):
        if spec[key] is None:
            raise ValueError(f"Design sheet is missing {label}.")
    return spec


def _nudge_payload(spec):
    if not spec.get("nudge"):
        return None
    return {
        "start_md": float(spec["nudge_start"]),
        "azimuth": float(spec["nudge_azi"]),
        "inc": float(spec["nudge_inc"]),
        "bur": float(spec["nudge_bur"]),
    }


def _inputs_from_spec(spec, info, well_name):
    rkb = float(spec["ground"]) + float(spec["rig"])
    profile = spec["profile"]
    inputs = {
        "Trajectory source": f"{profile} design",
        "Uploaded well name": well_name,
        "Surface Northing (m)": float(spec["surface_n"]),
        "Surface Easting (m)": float(spec["surface_e"]),
        "Ground Level (mASL)": float(spec["ground"]),
        "Rig Elevation (m)": float(spec["rig"]),
        "RKB Elevation (mASL)": rkb,
        "Target Northing (m)": float(spec["target_n"]),
        "Target Easting (m)": float(spec["target_e"]),
        "Target Depth (mASL)": float(spec["target_z"]),
        "Calculation Method": spec["method"],
        "Profile": profile,
        "KOP (m)": info.get("kop", spec.get("kop")),
        "BUR (deg/30m)": info.get("bur", spec.get("bur")),
        "Target Inclination (deg)": info.get("target_inc", spec.get("inc")),
        "TD Mode": spec.get("td_mode") or "Automatic",
        "Custom TD (m)": spec.get("custom_td") if spec.get("custom_td") is not None else "",
    }
    if profile == "S-Type":
        inputs["DOR (deg/30m)"] = info.get("dor", spec.get("dor"))
        inputs["Final Inclination (deg)"] = info.get("final_inc", spec.get("final_inc"))
    nudge = _nudge_payload(spec)
    if nudge:
        inputs["Nudging"] = (
            f"start MD {nudge['start_md']:.2f} m, "
            f"azimuth {nudge['azimuth']:.2f} deg, "
            f"inclination {nudge['inc']:.2f} deg, "
            f"BUR {nudge['bur']:.2f} deg/30m"
        )
    return inputs


def _with_solved_values(spec, info):
    solved = dict(spec)
    if info.get("kop") is not None:
        solved["kop"] = float(info["kop"])
    if info.get("bur") is not None:
        solved["bur"] = float(info["bur"])
    if info.get("target_inc") is not None:
        solved["inc"] = float(info["target_inc"])
    if info.get("dor") is not None:
        solved["dor"] = float(info["dor"])
    if info.get("final_inc") is not None:
        solved["final_inc"] = float(info["final_inc"])
    return solved


def design_record(name, spec, original_header=None, original_survey=None, original_design=None, updated=False):
    """Plan one designed well and package its trajectory."""
    nudge = _nudge_payload(spec)
    rkb = float(spec["ground"]) + float(spec["rig"])
    planned = plan_well_design(
        spec["profile"],
        spec["method"],
        spec["surface_n"],
        spec["surface_e"],
        rkb,
        spec["target_n"],
        spec["target_e"],
        spec["target_z"],
        kop=spec.get("kop"),
        target_inc=spec.get("inc"),
        bur=spec.get("bur"),
        dor=spec.get("dor"),
        final_inc=0.0 if spec.get("final_inc") is None else spec.get("final_inc"),
        nudge=nudge,
        td_mode=spec.get("td_mode") or "Automatic",
        custom_td=spec.get("custom_td"),
    )
    spec = _with_solved_values(spec, planned["info"])
    detailed = planned["detailed"]
    survey = planned["survey"][["MD", "Inclination", "Azimuth"]].copy()
    header = {
        "Well": name,
        "X": float(spec["surface_e"]),
        "Y": float(spec["surface_n"]),
        "Z": rkb,
    }
    geom = trajectory_geometry(
        spec["surface_n"], spec["surface_e"], rkb,
        spec["target_n"], spec["target_e"], spec["target_z"],
    )
    return {
        "name": name,
        "source": "design",
        "updated": bool(updated),
        "header": header,
        "survey": survey,
        "trajectory": trajectory_frame_from_detailed(detailed, name),
        "detailed": detailed,
        "summary": planned["summary"],
        "info": planned["info"],
        "inputs": _inputs_from_spec(spec, planned["info"], name),
        "geom": geom,
        "design": spec,
        "nudge": nudge,
        "p3_source": f"{spec['profile']} design",
        "original_header": original_header if original_header is not None else dict(header),
        "original_survey": None if original_survey is None else original_survey.copy(),
        "original_design": None if original_design is None else dict(original_design),
    }


def survey_record(name, header_row, survey_df, original_design=None):
    """Calculate one uploaded survey with minimum curvature."""
    header = pd.DataFrame([{
        "Well": name,
        "X": float(header_row["X"]),
        "Y": float(header_row["Y"]),
        "Z": float(header_row["Z"]),
    }])
    survey = survey_df.copy()
    survey["Well"] = name
    detailed, base_survey, surface = load_design_well(header, survey, name)
    surface_e, surface_n, surface_z = surface
    last = detailed.iloc[-1]
    first = detailed.iloc[0]
    summary = phase2_summary_from_frame(detailed, [
        ("RKB", float(first["MD"])),
        ("TD", float(last["MD"])),
    ])
    info = {
        "source": "Excel upload",
        "profile": "Survey",
        "well_name": name,
        "hd_target": float(math.hypot(last["Northing"] - surface_n, last["Easting"] - surface_e)),
        "target_tvd": float(last["TVD"]),
        "td": float(last["MD"]),
        "rkb_elevation": surface_z,
        "target_depth_masl": float(last["TVDSS"]),
    }
    inputs = {
        "Trajectory source": "Excel upload",
        "Uploaded well name": name,
        "Profile": "Survey",
        "Surface Northing (m)": surface_n,
        "Surface Easting (m)": surface_e,
        "Ground Level (mASL)": surface_z,
        "Rig Elevation (m)": 0.0,
        "RKB Elevation (mASL)": surface_z,
        "Target Northing (m)": float(last["Northing"]),
        "Target Easting (m)": float(last["Easting"]),
        "Target Depth (mASL)": float(last["TVDSS"]),
        "Calculation Method": "Uploaded survey (minimum curvature)",
    }
    geom = trajectory_geometry(
        surface_n, surface_e, surface_z,
        float(last["Northing"]), float(last["Easting"]), float(last["TVDSS"]),
    )
    stored_header = {"Well": name, "X": surface_e, "Y": surface_n, "Z": surface_z}
    base = base_survey[["MD", "Inclination", "Azimuth"]].copy()
    trajectory = calculate_all_wells(header, survey.assign(Well=name))
    return {
        "name": name,
        "source": "survey",
        "updated": False,
        "header": stored_header,
        "survey": base,
        "trajectory": trajectory,
        "detailed": detailed,
        "summary": summary,
        "info": info,
        "inputs": inputs,
        "geom": geom,
        "design": None,
        "nudge": None,
        "p3_source": "Excel upload",
        "original_header": dict(stored_header),
        "original_survey": base.copy(),
        "original_design": None if original_design is None else dict(original_design),
    }


def build_wells(header, survey, design):
    """Calculate every well in a workbook. Design rows take precedence."""
    headers = _header_map(header)
    if not headers and (design is None or design.empty):
        raise ValueError("Well_Header has no wells.")
    design_by_name = {}
    if design is not None:
        for _, row in design.iterrows():
            design_by_name[str(row["well"]).strip()] = row
    names = list(headers)
    for name in design_by_name:
        if name not in names:
            names.append(name)
    if not names:
        raise ValueError("No wells found in the workbook.")
    wells = {}
    for name in names:
        header_row = headers.get(name)
        try:
            if name in design_by_name:
                spec = spec_from_design_row(design_by_name[name], header_row)
                original_survey = None
                if survey is not None:
                    part = survey[survey["Well"].astype(str).str.strip() == name]
                    if not part.empty:
                        original_survey = part[["MD", "Inclination", "Azimuth"]].copy()
                record = design_record(
                    name, spec,
                    original_header=None if header_row is None else {
                        "Well": name,
                        "X": float(header_row["X"]),
                        "Y": float(header_row["Y"]),
                        "Z": float(header_row["Z"]),
                    },
                    original_survey=original_survey,
                    original_design=spec,
                    updated=False,
                )
            else:
                if header_row is None:
                    raise ValueError(f"No Well_Header row for {name}.")
                if survey is None:
                    raise ValueError(f"{name} has no survey and no design row.")
                part = survey[survey["Well"].astype(str).str.strip() == name]
                if part.empty:
                    raise ValueError(f"{name} has no survey and no design row.")
                record = survey_record(name, header_row, part)
        except Exception as exc:
            raise ValueError(f"{name}: {exc}") from exc
        wells[name] = record
    return wells


def infer_design(record):
    """Seed the editor from a calculated well."""
    if record.get("design"):
        return dict(record["design"])
    detailed = record["detailed"]
    first = detailed.iloc[0]
    last = detailed.iloc[-1]
    inclination = detailed["Inclination"].astype(float)
    built = detailed[inclination > 1.0]
    kop = float(built.iloc[0]["MD"]) if not built.empty else max(0.0, float(detailed["MD"].max()) * 0.3)
    hold = float(inclination.max()) if float(inclination.max()) > 1.0 else 25.0
    return {
        "profile": "J-Type",
        "surface_n": float(first["Northing"]),
        "surface_e": float(first["Easting"]),
        "ground": float(first["TVDSS"]),
        "rig": 0.0,
        "target_n": float(last["Northing"]),
        "target_e": float(last["Easting"]),
        "target_z": float(last["TVDSS"]),
        "method": "KOP + Inclination",
        "kop": kop,
        "inc": min(89.0, max(0.5, hold)),
        "bur": 2.0,
        "dor": 2.0,
        "final_inc": 0.0,
        "nudge": False,
        "nudge_start": 200.0,
        "nudge_azi": 35.0,
        "nudge_inc": 8.0,
        "nudge_bur": 2.0,
        "td_mode": "Automatic",
        "custom_td": float(last["MD"]),
    }


def apply_design(record, spec):
    """Recalculate one well and keep it as an updated version."""
    return design_record(
        record["name"],
        spec,
        original_header=record.get("original_header"),
        original_survey=record.get("original_survey"),
        original_design=record.get("original_design"),
        updated=True,
    )


def restore_original(record):
    """Return the well as it was uploaded."""
    if record.get("original_design"):
        return design_record(
            record["name"],
            record["original_design"],
            original_header=record.get("original_header"),
            original_survey=record.get("original_survey"),
            original_design=record.get("original_design"),
            updated=False,
        )
    if record.get("original_survey") is not None and record.get("original_header"):
        header_row = record["original_header"]
        survey = record["original_survey"].copy()
        survey["Well"] = record["name"]
        return survey_record(record["name"], header_row, survey, original_design=None)
    raise ValueError(f"{record['name']} has no uploaded survey or design to restore.")


def trajectory_well_summary(record):
    """TD and maximum inclination from the well's current calculated trajectory."""
    traj = None if record is None else record.get("trajectory")
    if traj is None or traj.empty or "MD" not in traj.columns:
        return None
    md = pd.to_numeric(traj["MD"], errors="coerce")
    if not md.notna().any():
        return None
    summary = {
        "td_md": float(md.max()),
        "td_tvd": None,
        "max_inclination": None,
        "max_inclination_md": None,
    }
    if "TVD" in traj.columns:
        tvd = pd.to_numeric(traj["TVD"], errors="coerce")
        if tvd.notna().any():
            summary["td_tvd"] = float(tvd.max())
    if "Inclination" in traj.columns:
        inc = pd.to_numeric(traj["Inclination"], errors="coerce")
        if inc.notna().any():
            idx = inc.idxmax()
            summary["max_inclination"] = float(inc.loc[idx])
            summary["max_inclination_md"] = float(md.loc[idx])
    return summary


def reconcile_offset_selection(stored, previous_options, visible_selected, candidates):
    """Fold a filtered multiselect back into the full offset selection.

    Wells that were not on screen stay selected. The subject well is never a
    candidate, so it cannot be reintroduced here.
    """
    allowed = list(candidates)
    allowed_set = set(allowed)
    if previous_options is None:
        return [name for name in stored if name in allowed_set]
    previous = set(previous_options)
    hidden = [name for name in stored if name in allowed_set and name not in previous]
    visible = [name for name in visible_selected if name in previous and name in allowed_set]
    chosen = set(hidden) | set(visible)
    return [name for name in allowed if name in chosen]


def modify_filtered_selection(stored, filtered, candidates, action):
    """Select or deselect only the wells that match the current search."""
    allowed = list(candidates)
    allowed_set = set(allowed)
    chosen = {name for name in stored if name in allowed_set}
    visible = [name for name in filtered if name in allowed_set]
    if action == "select":
        chosen.update(visible)
    elif action == "deselect":
        chosen.difference_update(visible)
    else:
        raise ValueError(f"Unknown offset selection action: {action}")
    return [name for name in allowed if name in chosen]


def concat_trajectories(wells, names):
    frames = [wells[name]["trajectory"] for name in names if name in wells]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _summary_row(record):
    detailed = record["detailed"]
    last = detailed.iloc[-1]
    geom = record["geom"]
    return {
        "Well": record["name"],
        "Source": "Updated design" if record.get("updated") else (
            "Design" if record.get("source") == "design" else "Survey"
        ),
        "Profile": (record.get("design") or {}).get("profile", "Survey"),
        "Survey_Stations": int(len(detailed)),
        "MD_Max_m": float(last["MD"]),
        "TVD_Max_m": float(detailed["TVD"].max()),
        "Surface_N": geom["surface_n"],
        "Surface_E": geom["surface_e"],
        "Surface_Z": geom["surface_z"],
        "Target_N": geom["target_n"],
        "Target_E": geom["target_e"],
        "Target_Z": geom["target_z"],
    }


def export_workbook(wells):
    """All current surveys in the upload format, plus a review summary.

    Edited wells are written from their updated survey stations, so the file
    calculates again by minimum curvature. A Design sheet is not written.
    """
    header_rows = []
    survey_frames = []
    summary_rows = []
    for name, record in wells.items():
        header_rows.append(record["header"])
        survey = record["survey"][["MD", "Inclination", "Azimuth"]].copy()
        survey.insert(0, "Well", name)
        survey_frames.append(survey)
        summary_rows.append(_summary_row(record))
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        pd.DataFrame(header_rows, columns=["Well", "X", "Y", "Z"]).to_excel(
            writer, sheet_name="Well_Header", index=False
        )
        pd.concat(survey_frames, ignore_index=True).to_excel(writer, sheet_name="Survey", index=False)
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Summary", index=False)
    bio.seek(0)
    return bio.getvalue()


def _spec_to_json(spec):
    if not spec:
        return None
    return _plain_json(spec)


def _record_to_json(record):
    return {
        "name": record["name"],
        "source": record["source"],
        "updated": bool(record.get("updated")),
        "header": _plain_json(record["header"]),
        "survey": frame_to_jsonable(record["survey"]),
        "design": _spec_to_json(record.get("design")),
        "original_header": _plain_json(record.get("original_header")),
        "original_survey": frame_to_jsonable(record.get("original_survey")),
        "original_design": _spec_to_json(record.get("original_design")),
    }


def _record_from_json(payload):
    name = str(payload["name"])
    design = payload.get("design")
    original_design = payload.get("original_design")
    original_header = payload.get("original_header")
    original_survey = frame_from_jsonable(payload.get("original_survey"))
    if design:
        return design_record(
            name, design,
            original_header=original_header,
            original_survey=original_survey,
            original_design=original_design,
            updated=bool(payload.get("updated")),
        )
    survey = frame_from_jsonable(payload.get("survey"))
    header = payload.get("header") or original_header
    if survey is None or header is None:
        raise ValueError(f"Saved well {name} has no survey.")
    survey = survey.copy()
    survey["Well"] = name
    record = survey_record(name, header, survey, original_design=original_design)
    record["original_header"] = original_header or record["original_header"]
    if original_survey is not None:
        record["original_survey"] = original_survey
    record["updated"] = bool(payload.get("updated"))
    return record


def wells_to_document(wells, inputs, subject, offsets, phase3_was_run):
    return {
        "version": 2,
        "inputs": _plain_json(inputs),
        "wells": [_record_to_json(wells[name]) for name in wells],
        "subject": subject,
        "offsets": list(offsets),
        "phase3_was_run": bool(phase3_was_run),
    }


def _v1_design_spec(inputs):
    method = str(inputs.get("p3_method") or "KOP + Inclination")
    if method == "KOP + BUR":
        kop, inc, bur = inputs.get("p3_kop_2"), None, inputs.get("p3_bur_2")
    elif method == "Inclination + BUR":
        kop, inc, bur = None, inputs.get("p3_inc_3"), inputs.get("p3_bur_3")
    else:
        method = "KOP + Inclination"
        kop, inc, bur = inputs.get("p3_kop_1"), inputs.get("p3_inc_1"), None
    td_mode = str(inputs.get("p3_td_mode") or "")
    td_mode = "Custom" if td_mode.lower().startswith("custom") else "Automatic"
    return {
        "profile": "J-Type",
        "surface_n": float(inputs.get("p3_surface_n")),
        "surface_e": float(inputs.get("p3_surface_e")),
        "ground": float(inputs.get("p3_ground")),
        "rig": float(inputs.get("p3_rig") or 0.0),
        "target_n": float(inputs.get("p3_target_n")),
        "target_e": float(inputs.get("p3_target_e")),
        "target_z": float(inputs.get("p3_target_z")),
        "method": method,
        "kop": None if kop is None else float(kop),
        "inc": None if inc is None else float(inc),
        "bur": None if bur is None else float(bur),
        "dor": None,
        "final_inc": None,
        "nudge": bool(inputs.get("p3_enable_nudge")),
        "nudge_start": float(inputs.get("p3_nudge_start") or 200.0),
        "nudge_azi": float(inputs.get("p3_nudge_azimuth") or 35.0),
        "nudge_inc": float(inputs.get("p3_nudge_inc") or 8.0),
        "nudge_bur": float(inputs.get("p3_nudge_bur") or 2.0),
        "td_mode": td_mode,
        "custom_td": None if inputs.get("p3_custom_td") in (None, "") else float(inputs.get("p3_custom_td")),
    }


def _unique_name(name, wells):
    if name not in wells:
        return name
    base = name
    index = 2
    while f"{base} ({index})" in wells:
        index += 1
    return f"{base} ({index})"


def document_to_state(document):
    """Restore version 2, or a version 1 single-well session when practical.

    Returns ``(wells, inputs, subject, offsets, phase3_was_run, warning)``.
    """
    if not isinstance(document, dict):
        raise ValueError("This file is not a saved anti-collision session.")
    version = document.get("version")
    if version == 2:
        wells = {}
        for payload in document.get("wells") or []:
            record = _record_from_json(payload)
            wells[record["name"]] = record
        if not wells:
            raise ValueError("The saved session has no wells.")
        inputs = document.get("inputs") or {}
        subject = document.get("subject")
        if subject not in wells:
            subject = next(iter(wells))
        offsets = [name for name in (document.get("offsets") or []) if name in wells and name != subject]
        if not offsets:
            offsets = [name for name in wells if name != subject]
        return wells, inputs, subject, offsets, bool(document.get("phase3_was_run")), ""

    if version != 1:
        raise ValueError("This file is not a saved anti-collision session.")

    inputs = document.get("inputs") or {}
    warning = ""
    wells = {}
    header = frame_from_jsonable(document.get("offset_header"))
    survey = frame_from_jsonable(document.get("offset_survey"))
    if header is not None and survey is not None and not header.empty and not survey.empty:
        try:
            wells.update(build_wells(header, survey, None))
        except Exception as exc:
            warning = f"Offset wells from the saved file were skipped: {exc}"

    new_header = frame_from_jsonable(document.get("new_well_header"))
    new_survey = frame_from_jsonable(document.get("new_well_survey"))
    subject = None
    if new_header is not None and new_survey is not None and not new_header.empty and not new_survey.empty:
        try:
            loaded = build_wells(new_header, new_survey, None)
            preferred = str(inputs.get("p3_design_well") or "").strip()
            if preferred not in loaded:
                preferred = next(iter(loaded))
            for name, record in loaded.items():
                target = name if name == preferred else name
                if target in wells and name != preferred:
                    continue
                if target in wells:
                    target = _unique_name(name, wells)
                    record = dict(record)
                    record["name"] = target
                    record["trajectory"] = record["trajectory"].copy()
                    record["trajectory"]["Well"] = target
                wells[target] = record
                if name == preferred:
                    subject = target
        except Exception as exc:
            warning = (warning + " " if warning else "") + f"Uploaded new well was skipped: {exc}"
    elif inputs:
        try:
            spec = _v1_design_spec(inputs)
            name = str(inputs.get("project_new_well") or "New Well").strip() or "New Well"
            name = _unique_name(name, wells)
            wells[name] = design_record(name, spec, original_design=spec, updated=False)
            subject = name
        except Exception as exc:
            warning = (warning + " " if warning else "") + (
                f"The saved J-type design could not be rebuilt: {exc}"
            )

    if not wells:
        raise ValueError(warning or "The saved session has no wells that can be restored.")
    if subject not in wells:
        subject = next(iter(wells))
    offsets = [name for name in wells if name != subject]
    return wells, inputs, subject, offsets, bool(document.get("phase3_was_run")), warning.strip()
