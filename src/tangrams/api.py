import json
import threading
import traceback
from pathlib import Path

import numpy as np

import jax.numpy as jnp
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from tangrams.sim import Sim, Settings
from tangrams.tangram import Tangram, NAMES
from tangrams.rearrange import Rearranger
from tangrams.presets import presets, POLYGONS

# HTTP endpoints for the target designer page (client/designer.html):
#   GET  /config: piece shapes, colors, board bounds, the sim's start layout, the built-in patterns
#       and the patterns the user chose to save
#   POST /plan: runs the rearrangement in the sim and returns every control step for playback
#   POST /patterns, DELETE /patterns/{name}: save / delete a user pattern (only when the user asks to)

router = APIRouter()

sim = Sim(settings=Settings(ctrl_dt=0.1, sim_dt=0.025))
rearranger = None # created on first use (jit compiles lazily anyway)
lock = threading.Lock() # one plan at a time; each takes ~10-15 s of CPU

SAVED_PATH = Path(__file__).resolve().parent / "saved_patterns.json" # {name: 7 polygons}

class Layout(BaseModel):
    pos: list[list[float]] # (7, 2)
    ang: list[float] # (7,)

class PatternRequest(BaseModel):
    name: str
    polygons: list[list[list[float]]]

class PlanRequest(BaseModel):
    polygons: list[list[list[float]]] # 7 target polygons, +y up
    start: Layout | None = None # where the pieces are now; defaults to the sim's start layout

def _layout(pos, ang) -> dict:
    return {"pos": np.round(np.asarray(pos), 4).tolist(), "ang": np.round(np.asarray(ang), 4).tolist()}

@router.get("/config")
def config():
    start = sim.reset()
    colors = sim.render_settings.shape_colors
    return {
        "names": NAMES,
        "vertices": [np.asarray(sim.SHAPES.vertices[i][:sim.SHAPES.n_vertices[i]]).tolist() for i in range(7)],
        "colors": ["#%02x%02x%02x" % tuple(int(c) for c in color) for color in colors],
        "bounds": np.asarray(sim.settings.bounds).tolist(),
        "dt": sim.settings.ctrl_dt,
        "start": _layout(start.pos, start.ang),
        "presets": {name: _layout(t.pos, t.ang) for name, t in presets().items()}, # centered on (0, 0)
        "saved": {name: _layout(t.pos, t.ang) for name, t in _saved().items()},
    }

def _read_saved() -> dict[str, list]:
    return json.loads(SAVED_PATH.read_text()) if SAVED_PATH.exists() else {}

def _saved() -> dict[str, Tangram]:
    return {name: Tangram.from_polygons(polys) for name, polys in _read_saved().items()}

@router.post("/patterns")
def save_pattern(req: PatternRequest):
    name = req.name.strip()
    if not name:
        raise HTTPException(400, "give the pattern a name")
    if name in POLYGONS:
        raise HTTPException(400, f"\"{name}\" is a built-in pattern; pick another name")
    try:
        target = Tangram.from_polygons(req.polygons)
    except ValueError as e:
        raise HTTPException(400, str(e))

    saved = _read_saved()
    saved[name] = [np.round(np.asarray(p), 4).tolist() for p in req.polygons]
    SAVED_PATH.write_text(json.dumps(saved, indent=1))
    return {"name": name, "layout": _layout(target.pos, target.ang)}

@router.delete("/patterns/{name}")
def delete_pattern(name: str):
    saved = _read_saved()
    if name not in saved:
        raise HTTPException(404, f"no saved pattern called \"{name}\"")
    del saved[name]
    SAVED_PATH.write_text(json.dumps(saved, indent=1))
    return {"deleted": name}

@router.post("/plan")
def plan(req: PlanRequest):
    global rearranger
    try:
        target = Tangram.from_polygons(req.polygons)
    except ValueError as e:
        raise HTTPException(400, str(e))

    state = sim.reset()
    if req.start is not None:
        state = state.replace(pos=jnp.asarray(req.start.pos), ang=jnp.asarray(req.start.ang))

    with lock:
        rearranger = rearranger or Rearranger(sim)
        try:
            res = rearranger.run(state, target)
        except (RuntimeError, ValueError) as e:
            raise HTTPException(422, f"the planner couldn't do this one: {e}")
        except Exception as e: # a bug: still answer in JSON so the page can show it
            traceback.print_exc()
            raise HTTPException(500, f"the planner crashed ({type(e).__name__}: {e}); see the server log")

    return {
        "frames": [_layout(s.pos, s.ang) for s in res.states],
        "phases": [{"name": p.name, "start": p.start, "piece": p.piece} for p in res.phases],
        "target": _layout(res.final_pos, res.final_ang),
    }
