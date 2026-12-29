"""What Slice picking remembers: `slices.json`, beside `settings.json`.

The computer's, like the settings, and no profile's: the cameras and the map
belong to this bench. A map is kept with the device and the resolution it
was measured on, and used on no other (`Rig.pixel_map`).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..config.app_settings import settings_path
from .manual_tip import DEFAULT_LENGTH_MM, DEFAULT_OVERLAP_MM

__all__ = ["OverviewMatch", "Placement", "SliceOverview", "SliceState",
           "load_state", "save_state", "state_path"]

log = logging.getLogger(__name__)


class Placement(BaseModel):
    """A plate as it was put down (`plate`): the axis's poses with the
    holder centered over its first and last well, the shift and turn they
    give, and the well to fill next."""

    model_config = ConfigDict(extra="ignore")

    load_name: str
    first_pose: tuple[float, float, float] | None = None
    last_pose: tuple[float, float, float] | None = None
    turn_deg: float | None = None
    shift: tuple[float, float] | None = None
    rim_z: float | None = None
    spacing_error_mm: float | None = None
    measured_at: datetime | None = None
    next_well: str | None = None
    full: bool = False


class OverviewMatch(BaseModel):
    """Where the microscope's picture lies in the upper camera's, taken at
    the overview pose (`overview.Registration`): measured once, on a dry
    slice, of these two cameras and modes."""

    model_config = ConfigDict(extra="ignore")

    matrix: list[list[float]]
    scale: float
    turn_deg: float
    mirrored: bool = False
    score: float
    micro_size: tuple[int, int]
    upper_size: tuple[int, int]
    micro_device: str | None = None
    upper_device: str | None = None
    measured_at: datetime | None = None


class SliceOverview(BaseModel):
    """The slice on the microscope now: its first overview, the dish's rim
    in it, and the lattice of its cuboids once a grid set it (origin,
    a step along a row, a step down a column, in that picture's pixels).
    After each move of the dish (Move dish): the rim then (`rim_center`,
    in the upper picture, None while not moved) and the slice's shift since
    the first overview (`shift`, upper pixels), what its names go by."""

    model_config = ConfigDict(extra="ignore")

    image: str
    taken_at: datetime
    # The slice's name and its neighbors in the stack, as typed: what its
    # cuboids are found by later, the slices laid one onto the next.
    name: str = ""
    before: str = ""
    after: str = ""
    dish_center: tuple[float, float]
    dish_radius: float
    lattice: tuple[tuple[float, float], tuple[float, float],
                   tuple[float, float]] | None = None
    rim_center: tuple[float, float] | None = None
    # Whether the rim was found in the first overview: the bench's upper
    # camera does not see all of it (2026-12-28), and then `dish_center` is
    # the picture's middle, no rim to measure a move from.
    rim_seen: bool = True
    shift: tuple[float, float] = (0.0, 0.0)
    moves: int = 0
    # The cuboids picked and skipped, by their slice names (`picking`).
    picked: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)


def default_slice_name(today: datetime | None = None) -> str:
    """Today's date, the first tumor and its first slice: "20261228_T1_S1"."""
    return f"{(today or datetime.now()):%Y%m%d}_T1_S1"


class SliceState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    # Which attached device each camera is (`cameras`): `device` is the
    # microscope's, the map's.
    device: str | None = None
    upper_device: str | None = None
    lower_device: str | None = None
    shown: str = "microscope"                       # the camera on screen
    # The upper and lower cameras' frames turned clockwise by this many
    # degrees as they are read (`cameras.Rotated`), by role: a camera
    # mounted turned on the rig. 0 when not kept.
    rotations: dict[str, int] = Field(default_factory=dict)
    matrix: list[list[float]] | None = None         # 2 x 3, see calibration
    map_device: str | None = None
    map_resolution: tuple[int, int] | None = None
    map_measured_at: datetime | None = None
    # The tool's Z when the map was made: it holds at that height (the lens
    # is not telecentric). None in a file from before.
    map_z_mm: float | None = None
    # The blade's directions on the picture at that calibration, from the
    # corner into the blade (`corner.Corner`): the L's own axes (`tool`).
    blade_across_px: tuple[float, float] | None = None
    blade_up_px: tuple[float, float] | None = None
    blade_angle_deg: float | None = None            # between the two blades
    # The blades this far from square at a calibration: said. The holder of
    # 2026-12-07 holds them 86 to 87.5 degrees apart (the bench photos), so
    # the plan's 3 would be said at every calibration; a change since the
    # last one is said by `Rig` at 1 degree.
    blade_square_tol_deg: float = 5.0

    # The tool (`tool`, SLICE_PLAN §9 step 3b). The axis: the nozzle's hole
    # seen with no tool on, and the pose then; of one camera and mode.
    axis_pixel: tuple[float, float] | None = None
    axis_pose: tuple[float, float, float] | None = None
    axis_device: str | None = None
    axis_resolution: tuple[int, int] | None = None
    axis_measured_at: datetime | None = None
    # The needle's mouth in the L's axes, mm, and the map (mounting) it
    # was measured against.
    needle_in_l_mm: tuple[float, float] | None = None
    needle_map_at: datetime | None = None
    # The holder (the printed pentagon): its middle in the L's axes and its
    # radius, mm, typed.
    holder_in_l_mm: tuple[float, float] | None = None
    holder_radius_mm: float | None = None

    sample: tuple[float, float, float] | None = None
    volume_ul: float = 100.0
    flow_rate: float = 280.0
    well_offset: tuple[float, float, float] = (-1.9, 0.7, 7.0)
    folder: str = ""

    # Each slot on a platform or not; one height for all (`deck`).
    platform_slots: list[int] = Field(default_factory=lambda: [5, 8, 9])
    platform_height_mm: float = 64.2
    # The fixed devices (`deck`): their slots, and their surfaces' Z as
    # typed until measured (SLICE_PLAN §9, steps 2 and 4). The bench's at
    # the start (2026-12-28).
    microscope_slot: int | None = Field(default=None, ge=1, le=11)
    lower_camera_slot: int | None = Field(default=None, ge=1, le=11)
    microscope_surface_mm: float = 91.0
    lower_camera_surface_mm: float = 67.5
    # When each surface was touched with the tool (`surface`); None while
    # it is as typed.
    microscope_surface_at: datetime | None = None
    lower_camera_surface_at: datetime | None = None
    # Where the tool goes over the lower camera's surface (`surface.over`):
    # the bench's lens is off its slot's center (2026-12-28). Used only
    # while it lies in the lower camera's slot.
    lower_camera_xy_mm: tuple[float, float] | None = (295.88, 227.74)
    # What a new robot session is loaded with: slot -> load name. No tip
    # rack: the tip is put on by hand (`manual_tip`).
    deck: dict[str, str] = Field(default_factory=lambda: {
        "5": "corning_96_wellplate_360ul_flat"})

    # The manual tip (`manual_tip`): its length as asked, the robot's own
    # overlap as last seen, and the slot its rack is told to stand in.
    manual_tip_length_mm: float = DEFAULT_LENGTH_MM
    manual_tip_overlap_mm: float = DEFAULT_OVERLAP_MM
    manual_tip_slot: int = Field(default=11, ge=1, le=11)

    # The grid a slice was chopped into (`grid`): the cuboids' size, 0.4 or
    # 0.25 mm or typed, and the cells' corner angle, typed to fit a hand's
    # cuts.
    cuboid_mm: float = Field(default=0.4, ge=0.1, le=2.0)
    grid_corner_deg: float = Field(default=90.0, ge=30.0, le=150.0)

    # The overview (`overview`): the pose the upper camera sees the dish
    # from, the microscope's field in its picture, the dish's diameter,
    # the rim's shift over the slice's (the rim stands higher; 1 until
    # measured on the bench), and the slice on the microscope now.
    overview_pose: tuple[float, float, float] | None = None
    overview_match: OverviewMatch | None = None
    overview_mirrored: bool = False
    dish_diameter_mm: float = Field(default=35.0, gt=5.0, le=150.0)
    # The dish's wall over the microscope's surface: the tool kept above it.
    dish_height_mm: float = Field(default=15.0, gt=0.0, le=60.0)
    rim_to_slice: float = Field(default=1.0, gt=0.5, le=2.0)
    slice_overview: SliceOverview | None = None
    # The slice under the microscope as typed, and the slices before and
    # after it in the stack; kept into its overview when that is taken.
    # The name: date_tumor_slice, "20261228_T1_S1" (the operator,
    # 2026-12-28); the old default "S1" read as the new one.
    slice_name: str = Field(default_factory=lambda: default_slice_name())
    slice_before: str = ""
    slice_after: str = ""

    @field_validator("slice_name")
    @classmethod
    def _old_default(cls, value: str) -> str:
        return default_slice_name() if value == "S1" else value

    # Cutting a cuboid free (`cut`): the slice's thickness, a layer, the
    # cross worked in at each, the press under the membrane, the speed and
    # the lift to drag at.
    slice_thickness_mm: float = Field(default=0.4, gt=0.0, le=2.0)
    cut_layer_mm: float = Field(default=0.05, gt=0.0, le=0.5)
    cut_wiggle_mm: float = Field(default=0.02, ge=0.0, le=0.2)
    cut_press_mm: float = Field(default=0.02, ge=0.0, le=0.1)
    cut_speed_mm_s: float = Field(default=0.5, gt=0.0, le=5.0)
    cut_lift_mm: float = Field(default=0.2, ge=0.0, le=1.0)
    # Dragging it out (`drag`): how far at most, the needle's suction reach
    # kept from every cuboid left, the speed, and the blades' length from the
    # corner kept clear of them.
    drag_max_mm: float = Field(default=1.5, gt=0.0, le=5.0)
    suction_reach_mm: float = Field(default=1.2, ge=0.0, le=5.0)
    drag_speed_mm_s: float = Field(default=0.2, gt=0.0, le=5.0)
    blade_mm: float = Field(default=1.0, ge=0.0, le=10.0)
    # The drag's start, left and up in turn (`drag.zigzag`): how much of
    # its way, 0 none, and each step.
    drag_zigzag_mm: float = Field(default=0.3, ge=0.0, le=2.0)
    drag_zigzag_step_mm: float = Field(default=0.05, gt=0.0, le=0.5)
    # Picking it up (`check`): the volume and flow rate (its own, not Manual
    # pick's), how high over the membrane the tool rises slowly (out of the
    # liquid) and at what speed, and how many times it is tried again.
    pick_volume_ul: float = Field(default=5.0, gt=0.0, le=50.0)
    pick_flow_ul_s: float = Field(default=10.0, gt=0.0, le=300.0)
    pick_rise_mm: float = Field(default=3.0, ge=0.0, le=20.0)
    pick_rise_speed_mm_s: float = Field(default=0.5, gt=0.0, le=5.0)
    pick_retries: int = Field(default=2, ge=0, le=5)
    # Washing it (`wash`): over the lower camera's middle, the tool this
    # high over the washing plate's bottom (the lower camera's surface), the
    # volume aspirated back, its flow rate and the wait between.
    wash_above_mm: float = Field(default=1.0, ge=0.2, le=10.0)
    wash_volume_ul: float = Field(default=5.0, gt=0.0, le=50.0)
    wash_flow_ul_s: float = Field(default=10.0, gt=0.0, le=300.0)
    wash_wait_s: float = Field(default=1.0, ge=0.0, le=30.0)
    # Picking it up again in the washing plate: the blade this high over its
    # bottom (a cuboid is 0.4 mm high; the needle is higher). Then into the
    # well this far under its rim.
    repick_above_mm: float = Field(default=0.5, ge=0.1, le=10.0)
    deposit_below_rim_mm: float = Field(default=1.0, ge=-5.0, le=10.0)
    # Where the upper camera looks from the holder, mm on the deck: the
    # gantry moved by this puts what the holder was over in the middle of
    # its picture (measured on A1 of a plate aligned). The well's photo
    # goes by it.
    upper_offset_mm: tuple[float, float] | None = None
    upper_offset_at: datetime | None = None
    # The cuboid model's file in `ml_models/`; "" for the first `.pt` there.
    cuboid_model: str = ""

    # The lower camera's map, made as the microscope's (`calibration`), at
    # the washing plate's bottom.
    lower_matrix: list[list[float]] | None = None
    lower_map_device: str | None = None
    lower_map_resolution: tuple[int, int] | None = None
    lower_map_measured_at: datetime | None = None
    lower_map_z_mm: float | None = None

    # Each plate's placement, by slot (`plate`).
    placements: dict[str, Placement] = Field(default_factory=dict)

    # The count of what is in the tip, for the tip it was counted in.
    in_tip_ul: float = 0.0
    tip_pickup: str | None = None


def state_path() -> Path:
    return settings_path().with_name("slices.json")


def load_state() -> SliceState:
    """The file, or the defaults when it is missing or cannot be read."""
    path = state_path()
    try:
        return SliceState.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return SliceState()
    except (OSError, ValueError, ValidationError) as exc:
        log.error("%s cannot be read, starting from the defaults: %s",
                  path, exc)
        return SliceState()


def save_state(state: SliceState) -> None:
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(state.model_dump(mode="json"), indent=2)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
