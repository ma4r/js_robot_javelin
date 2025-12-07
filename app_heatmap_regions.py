from __future__ import annotations

import enum
import math
import typing
from dataclasses import dataclass

import dash
import dash.development.base_component
import numpy as np
from dash import Dash, dcc, html, Input, Output, State, no_update
import plotly.graph_objs as go


def make_colorscale():
    # 0 -> red, 0.5 -> gray, 1 -> blue
    return [
        [0.0, "#d62728"],  # red
        [0.5, "#7f7f7f"],  # gray
        [1.0, "#1f77b4"],  # blue
    ]


# --- Code-only configuration for special handling of Region 4 (R4) ---
# Within R4, split along the x = y diagonal:
#   - if x > y: use this value
#   - if x < y: use this value
#   - on the diagonal (x == y): use the average of the two
R4_VALUE_WHEN_X_GT_Y = 1.0
R4_VALUE_WHEN_X_LT_Y = 0.0



class Mode(enum.Enum):
    FLAT = 0
    SLOPED = 1


@dataclass
class Region:
    """
    Immutable region configuration with validation in constructor.
    Accepts either Mode or string for mode ("flat"/"sloped").
    Enforces domain clamping to [0,1] and ensures x0<=x1, y0<=y1.
    Assumes at most one of sx or sy is non-zero for sloped regions.
    """
    name: str
    x0: float
    x1: float
    y0: float
    y1: float
    mode: typing.Union[Mode, str] = Mode.FLAT
    v0: float = 0.5
    sx: float = 0.0
    sy: float = 0.0

    def __post_init__(self):
        # Coerce to floats and clamp to [0,1]
        self.x0 = float(np.clip(float(self.x0), 0.0, 1.0))
        self.x1 = float(np.clip(float(self.x1), 0.0, 1.0))
        self.y0 = float(np.clip(float(self.y0), 0.0, 1.0))
        self.y1 = float(np.clip(float(self.y1), 0.0, 1.0))

        # Ensure proper ordering of bounds
        if self.x1 < self.x0:
            self.x0, self.x1 = self.x1, self.x0
        if self.y1 < self.y0:
            self.y0, self.y1 = self.y1, self.y0

        # Normalize/validate mode
        if isinstance(self.mode, str):
            m = self.mode.lower().strip()
            if m == "sloped":
                self.mode = Mode.SLOPED
            else:
                self.mode = Mode.FLAT
        elif not isinstance(self.mode, Mode):
            self.mode = Mode.FLAT

        # Zero-out near-zero slopes
        self.sx = float(self.sx or 0.0)
        self.sy = float(self.sy or 0.0)
        if abs(self.sx) < 1e-15:
            self.sx = 0.0
        if abs(self.sy) < 1e-15:
            self.sy = 0.0

        # If flat mode, ignore slopes
        if self.mode == Mode.FLAT:
            self.sx = 0.0
            self.sy = 0.0
        else:
            # Sloped: enforce only one slope component
            if self.sx != 0.0 and self.sy != 0.0:
                raise ValueError(f"Region '{self.name}': only one of sx or sy can be non-zero")

    def is_sloped(self) -> bool:
        return self.mode == Mode.SLOPED and (self.sx != 0.0 or self.sy != 0.0)

    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    def value_grid(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """
        Compute a grid of values for this region.
        For sloped: value = v0 + sx*(x - x0) + sy*(y - y0)
        """
        if self.is_sloped():
            return self.v0 + self.sx * (X - self.x0) + self.sy * (Y - self.y0)
        return np.full_like(X, fill_value=self.v0)
def compute_region_value(X: np.ndarray, Y: np.ndarray,
                         mode: typing.Union[Mode, str],
                         v0: float,
                         sx: float,
                         sy: float,
                         x0: float,
                         y0: float) -> np.ndarray:
    """
    Compute values for a region on the grid.
    mode: "flat" or "sloped"
    For sloped: value = v0 + sx*(x - x0) + sy*(y - y0)
    """
    is_sloped = (mode == Mode.SLOPED) or (isinstance(mode, str) and str(mode).lower() == "sloped")
    if is_sloped:
        return v0 + sx * (X - x0) + sy * (Y - y0)
    # flat
    return np.full_like(X, fill_value=v0)


def _area_split_along_diag_from_t1_t2(t1: float, t2: float) -> tuple[float, float, float]:
    """
    Compute areas within the rectangle [t1,1] x [t2,1] split by the line x = y.
    Returns (area_rect, area_x_gt_y, area_x_lt_y).
    The diagonal itself has zero area and is ignored.
    """
    t1 = float(np.clip(t1, 0.0, 1.0))
    t2 = float(np.clip(t2, 0.0, 1.0))
    xlen = 1.0 - t1
    ylen = 1.0 - t2
    if xlen <= 0.0 or ylen <= 0.0:
        return 0.0, 0.0, 0.0

    rect_area = xlen * ylen

    if t1 <= t2:
        # A(x>y) = ∫_{y=t2..1} (1 - y) dy
        area_gt = 0.5 * (1.0 - t2) ** 2
    else:
        # A(x>y) = ∫_{y=t2..t1} (1 - t1) dy + ∫_{y=t1..1} (1 - y) dy
        area_gt = (t1 - t2) * (1.0 - t1) + 0.5 * (1.0 - t1) ** 2

    area_lt = max(rect_area - area_gt, 0.0)
    return rect_area, area_gt, area_lt


def _area_split_along_diag_in_rect(x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float]:
    """
    Generalization of area split by x=y for any rectangle [x0,x1]x[y0,y1].
    Returns (area_rect, area_x_gt_y, area_x_lt_y).
    """
    # Clamp to domain and order properly
    x0 = float(np.clip(x0, 0.0, 1.0))
    x1 = float(np.clip(x1, 0.0, 1.0))
    y0 = float(np.clip(y0, 0.0, 1.0))
    y1 = float(np.clip(y1, 0.0, 1.0))
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0

    if x1 <= x0 or y1 <= y0:
        return 0.0, 0.0, 0.0

    rect_area = (x1 - x0) * (y1 - y0)

    # Compute area where x > y within the rectangle
    area_gt = 0.0
    # Segment A: y in [y0, min(y1, x0)] -> width = (x1 - x0)
    ya = y0
    yb = min(y1, x0)
    if yb > ya:
        area_gt += (x1 - x0) * (yb - ya)
    # Segment B: y in [max(y0, x0), min(y1, x1)] -> width = (x1 - y)
    yc = max(y0, x0)
    yd = min(y1, x1)
    if yd > yc:
        area_gt += (x1 * (yd - yc)) - (yd * yd - yc * yc) / 2.0

    area_lt = max(rect_area - area_gt, 0.0)
    return rect_area, area_gt, area_lt


def _integrate_linear_over_rect(v0: float,
                                sx: float,
                                sy: float,
                                x0_ref: float,
                                y0_ref: float,
                                xr0: float,
                                xr1: float,
                                yr0: float,
                                yr1: float) -> float:
    """
    NOTE: Retained for reference; not used by the current shape-based approach.
    Analytic integral of v(x,y) = v0 + sx*(x - x0_ref) + sy*(y - y0_ref)
    over rectangle [xr0, xr1] x [yr0, yr1].
    """
    x0, x1 = float(min(xr0, xr1)), float(max(xr0, xr1))
    y0, y1 = float(min(yr0, yr1)), float(max(yr0, yr1))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    xlen = x1 - x0
    ylen = y1 - y0
    area = xlen * ylen

    base = v0 * area
    term_x = ylen * sx * (((x1 - x0_ref) ** 2 - (x0 - x0_ref) ** 2) / 2.0)
    term_y = xlen * sy * (((y1 - y0_ref) ** 2 - (y0 - y0_ref) ** 2) / 2.0)

    return base + term_x + term_y

def _calc_flat(x0,y0,x1,y1,v):
    return abs(x1-x0)*abs(y1-y0)*v
def _calc_y_slope(x0,y0,x1,y1,v,slope):
    y_diff = y1 - y0
    x_diff = x1 - x0
    y0_val = v
    y1_val = slope*y_diff+v
    return ((y0_val + y1_val)/2.0)*y_diff*x_diff

def _calc_x_slope(x0,y0,x1,y1,v,slope):
    # Linear variation along x only. Average of values at x0 and x1 times area.
    x_diff = x1 - x0
    y_diff = y1 - y0
    x0_val = v
    x1_val = slope * x_diff + v
    return ((x0_val + x1_val) / 2.0) * x_diff * y_diff

def _calc_split_region(t1: float, t2: float, v_gt: float, v_lt: float) -> float:
    """
    Compute volume for R4 over [t1,1]x[t2,1] split by x=y:
      - value = v_gt where x > y
      - value = v_lt where x < y
    Points exactly on the diagonal have zero measure and are ignored.
    """
    rect_area, area_gt, area_lt = _area_split_along_diag_from_t1_t2(t1, t2)
    if rect_area <= 0:
        return 0.0
    return v_gt * area_gt + v_lt * area_lt


def _calc_split_region_rect(x0: float, y0: float, x1: float, y1: float, v_gt: float, v_lt: float) -> float:
    """
    Volume for a rectangle [x0,x1]x[y0,y1] split by x=y with constants
    v_gt for x>y and v_lt for x<y.
    """
    rect_area, area_gt, area_lt = _area_split_along_diag_in_rect(x0, y0, x1, y1)
    if rect_area <= 0:
        return 0.0
    return v_gt * area_gt + v_lt * area_lt
def _calc_region_volume(region: Region) -> float:
    x0, x1, y0, y1 = region.x0, region.x1, region.y0, region.y1
    if x1 <= x0 or y1 <= y0:
        return 0.0
    if not region.is_sloped():
        return _calc_flat(x0, y0, x1, y1, float(region.v0))
    # Only one slope component is allowed (validated in constructor).
    if region.sx != 0.0:
        return _calc_x_slope(x0, y0, x1, y1, float(region.v0), float(region.sx))
    else:
        return _calc_y_slope(x0, y0, x1, y1, float(region.v0), float(region.sy))

def build_volume_summary(regions: list[Region]) -> typing.List[dash.development.base_component.Component]:
    """
    Compute exact (analytical) volumes under each region.
    Special handling for R4 and R6: split along x=y with constants
    R4_VALUE_WHEN_X_GT_Y (for x>y) and R4_VALUE_WHEN_X_LT_Y (for x<y).
    """

    vols = [html.Div("Volumes (analytical):", style={"fontWeight": "bold", "marginBottom": "6px"})]
    VT = 0.0
    for region in regions:
        if region.name in ("R4", "R6"):
            V = _calc_split_region_rect(float(region.x0), float(region.y0), float(region.x1), float(region.y1),
                                        float(R4_VALUE_WHEN_X_GT_Y), float(R4_VALUE_WHEN_X_LT_Y))
        else:
            V = _calc_region_volume(region)
        vols.append(html.Div(f"{region.name}: {V:.6f}"))
        VT += V

    return [
        *vols,
        html.Hr(style={"margin": "6px 0"}),
        html.Div(f"Total = {VT:.6f}", style={"fontWeight": "bold"}),
        html.Div(f"Opponent = {1-VT:.6f}", style={"fontWeight": "bold"})
    ]


def _compute_grid_and_regions(resolution: int, regions: list[Region]):
    n = int(np.clip(int(resolution), 25, 600))

    # Grid over [0,1] x [0,1]
    x = np.linspace(0.0, 1.0, n)
    y = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(x, y)

    Z = np.full((n, n), 0.5, dtype=float)  # default background mid gray

    # Apply 4 regions in order; later regions override earlier ones
    rect_shapes = []
    annotations = []
    for i, region in enumerate(regions, start=1):
        x0, x1, y0, y1 = region.x0, region.x1, region.y0, region.y1
        if x1 <= x0 or y1 <= y0:
            continue
        mask = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
        if not np.any(mask):
            continue

        if i == 4 or i == 6:
            # Special handling for Region 4: split along x = y within R4 bounds
            gt = mask & (X > Y)
            lt = mask & (X < Y)
            eq = mask & (X == Y)
            Z[gt] = R4_VALUE_WHEN_X_GT_Y
            Z[lt] = R4_VALUE_WHEN_X_LT_Y
            if np.any(eq):
                Z[eq] = 0.5 * (R4_VALUE_WHEN_X_GT_Y + R4_VALUE_WHEN_X_LT_Y)
        else:
            Zi = region.value_grid(X, Y)
            Z[mask] = Zi[mask]

        # Shape overlay for region boundary (all borders in black)
        rect_shapes.append(dict(
            type="rect",
            x0=x0, x1=x1, y0=y0, y1=y1,
            xref="x", yref="y",
            line=dict(color="black", width=2),
            fillcolor="rgba(0,0,0,0)",
            layer="above"
        ))
        # Friendly mode label
        mode_label = "sloped" if region.is_sloped() else "flat"
        annotations.append(dict(
            x=(x0 + x1) / 2, y=(y0 + y1) / 2,
            xref="x", yref="y",
            text=f"{region.name}: {mode_label}",
            showarrow=False,
            font=dict(size=10, color="black")
        ))

    # Clamp Z to [0,1]
    np.clip(Z, 0.0, 1.0, out=Z)

    return x, y, Z, rect_shapes, annotations


def build_heatmap_figure(resolution: int, regions: list[Region]) -> go.Figure:
    x, y, Z, rect_shapes, annotations = _compute_grid_and_regions(resolution, regions)

    heatmap = go.Heatmap(
        x=x, y=y, z=Z,
        zmin=0.0, zmax=1.0,
        colorscale=make_colorscale(),
        colorbar=dict(title="value", thickness=12),
        showscale=True,
        showlegend=False,
    )

    layout = go.Layout(
        title=dict(text=f"Configurable 2D Heatmap ({len(regions)} Piecewise Regions)", x=0.5),
        xaxis=dict(title="x", range=[0, 1]),
        yaxis=dict(title="y", range=[0, 1], scaleanchor="x", scaleratio=1),
        margin=dict(l=60, r=10, t=50, b=50),
        shapes=rect_shapes,
        annotations=annotations,
    )

    return go.Figure(data=[heatmap], layout=layout)


def build_surface_figure(resolution: int, regions: list[Region]) -> go.Figure:
    x, y, Z, _, _ = _compute_grid_and_regions(resolution, regions)

    surface = go.Surface(
        x=x,
        y=y,
        z=Z,
        cmin=0.0,
        cmax=1.0,
        colorscale=make_colorscale(),
        showscale=True,
        colorbar=dict(title="value", thickness=12),
        showlegend=False,
    )

    layout = go.Layout(
        title=dict(text="3D Surface (height = value)", x=0.5),
        scene=dict(
            xaxis=dict(title="x", range=[0, 1]),
            yaxis=dict(title="y", range=[0, 1]),
            zaxis=dict(title="value", range=[0, 1]),
            aspectmode="cube",
        ),
        margin=dict(l=10, r=10, t=50, b=10),
    )

    return go.Figure(data=[surface], layout=layout)


app = Dash(__name__)


def region_controls( defaults: dict):
    return html.Fieldset([
        html.Legend(f"Fields"),
        html.Div([

        ], style={"marginBottom": "8px"}),
        html.Div([
            html.Label("t1"), html.Button("Nash Equilibrium", id="t1-nash", n_clicks=0,
                        style={"marginRight": "8px","marginLeft":"8px"}),
            html.Button("Javelin", id="t1-javelin", n_clicks=0),
            dcc.Checklist(id="cheat",options=["Cheat"],value=[]),

            dcc.Slider(id=f"t1", min=0, max=1, step=0.001,marks={k/10:str(k/10) for k in range(0,10,2)},
                       value=defaults.get("t1", 0.5),tooltip={"always_visible": False,"placement":"bottom"}),
        ], style={"flex": "5", "minWidth": "200px"}),
        html.Div([
            html.Label("t2"),
            html.Button("Nash Equilibrium", id="t2-nash", n_clicks=0,
                        style={"marginRight": "8px","marginLeft":"8px"}),
            html.Button("Javelin", id="t2-javelin", n_clicks=0,
                        style={"marginRight": "8px","marginLeft":"8px"}),
            dcc.Checklist(
                id="t2-counter",
                options=[{"label": "Counter", "value": "counter"}],
                value=[],
                disabled=True,
            ),
            dcc.Slider(id=f"t2", min=0, max=1, step=0.001,marks={k/10:str(k/10) for k in range(0,10,2)},
                       value=defaults.get("t2", 0.5),tooltip={"always_visible": False,"placement":"bottom"}),
        ], style={"flex": "5", "minWidth": "200px"}),
    ])


nash_equil = (math.sqrt(5)-1)/2
javelin_equil = (5-math.sqrt(5))/4
counter_equil = 7.0/12.0
@app.callback(Output('t2-counter', 'disabled'), Input('cheat', 'value'))
def toggle_counter_checklist(cheat_value):
    # Enable the 'counter' checklist only when cheat is enabled
    return not _is_cheat_enabled(cheat_value)

@app.callback(Output('t2', 'disabled'), Input('t2-counter', 'value'))
def toggle_t2_disabled(counter_value):
    # Disable the t2 slider when counter mode is enabled
    return _is_counter_enabled(counter_value)
@app.callback(
    [Output('t1', 'value'), Output('t2', 'value')],
    [
        Input('t1-nash', 'n_clicks'),
        Input('t1-javelin', 'n_clicks'),
        Input('t2-nash', 'n_clicks'),
        Input('t2-javelin', 'n_clicks'),
        Input('t2-counter', 'value'),  # lock t2 when counter is enabled
    ],
    [State('t1', 'value'), State('t2', 'value')]
)
def set_slider_value(t1_nash_n, t1_javelin_n, t2_nash_n, t2_javelin_n, t2_counter_value, t1_value, t2_value):
    ctx = dash.callback_context

    # Determine if counter is enabled
    counter_on = _is_counter_enabled(t2_counter_value)

    # Default: keep current values
    new_t1 = t1_value
    new_t2 = t2_value

    # Apply button effects if any button triggered
    if ctx.triggered:
        button_id = ctx.triggered_id
        if button_id == 't1-nash':
            new_t1 = nash_equil
        elif button_id == 't1-javelin':
            new_t1 = javelin_equil
        elif button_id == 't2-nash':
            new_t2 = nash_equil
        elif button_id == 't2-javelin':
            new_t2 = javelin_equil

    # If counter is on, force t2 to counter_equil regardless of which button was pressed
    if counter_on:
        new_t2 = counter_equil

    return new_t1, new_t2


default_regions = {
    "t1":0.5,
    "t2":0.5,
}


app.layout = html.Div(
    style={"fontFamily": "Arial, sans-serif", "padding": "10px"},
    children=[
        html.H3("2D Heatmap and 3D Surface (height = value)"),
        html.P(
            "Domain: x,y in [0,1]. Value in [0,1] mapped to colors: 0=red, 0.5=gray, 1=blue. "
            "Regions are rectangular, flat or sloped. The 3D surface shows the same values as height."
        ),

        html.Div([
            html.Div([
                html.Label("Resolution (grid size per axis)"),
                dcc.Slider(id="resolution", min=50, max=500, step=10, value=200,
                           marks={50: "50", 200: "200", 500: "500"},
                           tooltip={"placement": "bottom", "always_visible": False}),
            ], style={"minWidth": "300px", "flex": "1 1 300px"}),
        ], style={"display": "flex", "gap": "24px", "flexWrap": "wrap", "alignItems": "center"}),

        html.Div([
            html.Div(region_controls(default_regions), style={"flex": "1 1 360px"}),
        ], style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(360px, 1fr))", "gap": "12px", "marginTop": "12px"}),

        # Analytical volumes summary moved under the field sliders
        html.Div(
            id="volume-summary",
            style={
                "marginTop": "10px",
                "padding": "8px 12px",
                "backgroundColor": "#f7f7f7",
                "border": "1px solid #ddd",
                "borderRadius": "6px",
                "fontFamily": "Consolas, Monaco, monospace",
            },
            children=[
                html.Span("Volumes (analytical) will appear here once parameters change.")
            ],
        ),

        html.Div([
            dcc.Graph(id="heatmap", style={"height": "70vh"}),
            dcc.Graph(id="surface3d", style={"height": "70vh"}),
        ], style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(360px, 1fr))", "gap": "16px", "marginTop": "10px"}),
    ]
)



# --- Small helpers to keep the callback readable ---
def _is_cheat_enabled(cheat_input) -> bool:
    """Return True if the cheat checkbox is enabled.
    Accepts Dash Checklist values: list/tuple/set or a truthy scalar.
    """
    try:
        # Typical case: a list of selected labels
        if isinstance(cheat_input, (list, tuple, set)):
            lowered = {str(v).strip().lower() for v in cheat_input}
            return any(v in lowered for v in ("cheat", "true", "1", "yes"))
    except Exception:
        pass
    return bool(cheat_input)

def _is_counter_enabled(counter_input) -> bool:
    """Return True if the counter checkbox is enabled.
    Accepts Dash Checklist values: list/tuple/set or a truthy scalar.
    """
    try:
        # Typical case: a list of selected labels
        if isinstance(counter_input, (list, tuple, set)):
            lowered = {str(v).strip().lower() for v in counter_input}
            return any(v in lowered for v in ("counter", "true", "1", "yes"))
    except Exception:
        pass
    return bool(counter_input)

def _params_to_regions_and_res(t1: float, t2: float, res: int, cheat_input,counter_input):
    """Build Region objects and effective resolution from UI parameters."""
    cheat_on = _is_cheat_enabled(cheat_input)
    counter_on = _is_counter_enabled(counter_input)
    eff_t1 = t1 if not cheat_on else 0.5


    # Protect against division by zero when t1 or t2 are 1.0
    denom_x = max(1 - (eff_t1 or 0.0), 1e-6)
    denom_y = max(1 - (t2 or 0.0), 1e-6)
    resolution = res or 200

    # Construct Region objects with validation in constructor
    if not counter_on:
        r1 = Region(name="R1", x0=0, x1=eff_t1, y0=0, y1=t2, mode=Mode.FLAT, v0=0.5)
        r2 = Region(name="R2", x0=eff_t1, x1=1, y0=0, y1=t2, mode=Mode.SLOPED, v0=eff_t1,
                    sx=(1 - eff_t1) / denom_x)
        r3 = Region(name="R3", x0=0, x1=t1, y0=t2, y1=1, mode=Mode.SLOPED, v0=1 - t2,
                    sy=(t2 - 1) / denom_y)
        r4 = Region(name="R4", x0=t1, x1=1, y0=t2, y1=1, mode=Mode.FLAT, v0=1)
        return [r1, r2, r3, r4], resolution

    else:
        r1 = Region(name="R1", x0=0, x1=eff_t1, y0=0, y1=t2, mode=Mode.FLAT, v0=0.5)
        r2 = Region(name="R2", x0=eff_t1, x1=1, y0=0, y1=t2, mode=Mode.SLOPED, v0=eff_t1,
                    sx=(1 - eff_t1) / denom_x)
        r3 = Region(name="R3", x0=0, x1=t1, y0=nash_equil, y1=1, mode=Mode.SLOPED, v0=1 - nash_equil,
                    sy=(nash_equil - 1) / (1-nash_equil))
        r4 = Region(name="R4", x0=t1, x1=1, y0=nash_equil, y1=1, mode=Mode.FLAT, v0=1)

        r5 = Region(name="R5", x0=0, x1=0.5, y0=t2, y1=nash_equil, mode=Mode.SLOPED, v0=1-t2,sy=( t2-nash_equil) / (nash_equil-t2 ))
        r6 = Region(name="R6", x0=0.5, x1=1, y0=t2, y1=nash_equil, mode=Mode.FLAT, v0=1)

        return [r1, r2, r3, r4,r5,r6], resolution
    raise ValueError("Invalid parameters")

@app.callback(
    [
        Output("volume-summary", "children"),
        Output("heatmap", "figure"),
        Output("surface3d", "figure"),
    ],
    [
        Input("resolution", "value"),
        Input("t1", "value"), Input("t2", "value"),
        Input("cheat","value"),
        Input("t2-counter","value")
    ]
)
def update_heatmap(res, t1, t2, cheat, counter):
    # Pure computation: build regions and figures based on current inputs
    regions, resolution = _params_to_regions_and_res(t1, t2, res, cheat, counter)

    volumes = build_volume_summary(regions)
    heatmap_fig = build_heatmap_figure(resolution, regions)
    surface_fig = build_surface_figure(resolution, regions)

    return volumes, heatmap_fig, surface_fig



if __name__ == "__main__":
    app.run(debug=True)
