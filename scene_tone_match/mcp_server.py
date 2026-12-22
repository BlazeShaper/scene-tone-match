"""Zero-dependency stdio JSON-RPC 2.0 MCP server for scene-tone-match.

Run via `scene-tone-match-mcp` or `python -m scene_tone_match.mcp_server`.
Exposes CPU-only Director of Photography auditing tools returning compact,
root-cause-prioritized JSON briefs directly to any MCP-compatible agent.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from . import __version__
from .model import (
    audit_frame,
    color_audit,
    detect_defects,
    multi_cam_consistency,
    optics_audit,
    texture_audit,
    tiling_audit,
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "audit_frame",
        "description": (
            "Run a 5-layer CPU visual quality audit on a single frame or a same-camera "
            "(current, reference) pair. Returns a prioritized Director brief with status, "
            "score (0..100), verdict, cinematographic profile, and concrete engine params."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "frame": {"type": "string", "description": "Absolute path to the current frame PNG/JPG."},
                "reference": {"type": "string", "description": "Optional path to same-camera reference frame."},
                "compact": {"type": "boolean", "default": True, "description": "Emit concise brief (~75% fewer tokens)."},
            },
            "required": ["frame"],
        },
    },
    {
        "name": "scan_folder",
        "description": (
            "Scan matching frames across a reference folder and current build folder on CPU "
            "and return only flagged frames with prioritized actions and pixel bboxes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ref_folder": {"type": "string", "description": "Folder of reference screenshots."},
                "cur_folder": {"type": "string", "description": "Folder of current build screenshots."},
                "compact": {"type": "boolean", "default": True},
            },
            "required": ["ref_folder", "cur_folder"],
        },
    },
    {
        "name": "multi_cam_consistency",
        "description": (
            "Check shot-to-shot exposure, white-balance tint, color temperature, and saturation "
            "continuity across multiple cameras of the same scene without a reference image."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "folder": {"type": "string", "description": "Folder containing 2+ camera PNG/JPG shots."},
                "frames": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Explicit list of 2+ image paths (alternative to folder).",
                },
                "compact": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "detect_defects",
        "description": (
            "Detect missing/moved 3D geometry, dead local lights, camera shifts, or broken frames "
            "between a reference and current frame (immune to <= 6 px 3D camera breathing)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "reference": {"type": "string"},
                "current": {"type": "string"},
            },
            "required": ["reference", "current"],
        },
    },
    {
        "name": "optics_audit",
        "description": "Check focus blur (shallow-DoF safe), high-ISO noise, path-tracing fireflies, 8-bit banding, and horizon roll.",
        "inputSchema": {
            "type": "object",
            "properties": {"frame": {"type": "string"}},
            "required": ["frame"],
        },
    },
    {
        "name": "color_audit",
        "description": "Check off-Planckian green/purple casts, lifted blacks, flat lighting, saturation, lighting_key, key_to_fill_ev, and subject separation.",
        "inputSchema": {
            "type": "object",
            "properties": {"frame": {"type": "string"}},
            "required": ["frame"],
        },
    },
    {
        "name": "texture_audit",
        "description": "Detect missing-magenta, 2D Fourier UV checkerboard, or untextured clay defects with pixel bbox.",
        "inputSchema": {
            "type": "object",
            "properties": {"frame": {"type": "string"}},
            "required": ["frame"],
        },
    },
    {
        "name": "tiling_audit",
        "description": "Detect excessive organic UV texture repetition on large floors/walls via 2D autocorrelation.",
        "inputSchema": {
            "type": "object",
            "properties": {"frame": {"type": "string"}},
            "required": ["frame"],
        },
    },
]


def _dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "audit_frame":
        return audit_frame(args["frame"], args.get("reference"), compact=bool(args.get("compact", True)))
    if name == "scan_folder":
        ref_dir, cur_dir = Path(args["ref_folder"]), Path(args["cur_folder"])
        refs = {f.name: f for f in sorted(ref_dir.iterdir()) if f.suffix.lower() in (".png", ".jpg", ".jpeg")}
        pairs = [(nm, refs[nm], cur_dir / nm) for nm in refs if (cur_dir / nm).exists()]
        compact = bool(args.get("compact", True))
        flagged, clean = [], []
        for nm, rp, cp in pairs:
            res = audit_frame(cp, rp, compact=compact)
            acts = res["actions"]
            if acts:
                flagged.append(dict(frame=nm, **res) if compact else dict(frame=nm, status=res["status"], score=res["score"], verdict=res["verdict"], actions=acts))
            else:
                clean.append(nm)
        return dict(schema_version="1.0", total=len(pairs), flagged=len(flagged), clean=len(clean), issues=flagged)
    if name == "multi_cam_consistency":
        if args.get("frames"):
            fs = [Path(p) for p in args["frames"]]
        elif args.get("folder"):
            fs = sorted(f for f in Path(args["folder"]).iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
        else:
            raise ValueError("Provide either 'folder' or 'frames'")
        return multi_cam_consistency(fs, compact=bool(args.get("compact", True)))
    if name == "detect_defects":
        return detect_defects(args["reference"], args["current"])
    if name == "optics_audit":
        return optics_audit(args["frame"])
    if name == "color_audit":
        return color_audit(args["frame"])
    if name == "texture_audit":
        return texture_audit(args["frame"])
    if name == "tiling_audit":
        return tiling_audit(args["frame"])
    raise ValueError(f"Unknown tool: {name}")


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    method = req.get("method")
    req_id = req.get("id")
    if method == "notifications/initialized" or req_id is None:
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "scene-tone-match", "version": __version__},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = req.get("params") or {}
        try:
            payload = _dispatch_tool(str(params.get("name", "")), params.get("arguments") or {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=1)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
