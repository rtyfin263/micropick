"""What stands in each slot of Slice picking's deck (SLICE_PLAN §9, step 2).

A slot holds the **microscope**, the **lower camera**, a labware or nothing,
and stands on a platform or not. What a thing is for comes from where it is,
never from a setting of its own: the microscope's slot is the slice's, the
lower camera's the washing plate's, a plate's slot that plate's. The two
devices are fixed, like the main program's deck modules, each in one slot at
most and each with its surface height (the slice's membrane, the washing
plate's bottom), typed here until step 4 measures it. The platforms share
one height.

The robot is told only of the labware (`Rig.load`); the devices and the
surfaces are this program's. No Qt here.
"""

from __future__ import annotations

__all__ = ["DEVICES", "NAMES", "SLOTS", "TRASH_SLOT", "contents",
           "device_in", "problems", "refusal", "slot_of"]

MICROSCOPE = "microscope"
LOWER_CAMERA = "lower_camera"
DEVICES = (MICROSCOPE, LOWER_CAMERA)
NAMES = {MICROSCOPE: "Microscope", LOWER_CAMERA: "Lower camera"}
SLOTS = range(1, 12)
TRASH_SLOT = 12
# Slots a device may not stand in, and why. Slot 3: the upper camera over a
# microscope there takes the head into the robot's edge (the bench,
# 2026-12-28).
NOT_IN = {MICROSCOPE: {3: "the head hits the robot's edge when the upper "
                          "camera looks at it"}}


def refusal(device: str, slot: int) -> str:
    """Why `device` may not stand in `slot`, as a sentence, or ""."""
    why = NOT_IN.get(device, {}).get(slot)
    return f"Slot {slot} takes no {NAMES[device].lower()}: {why}." if why \
        else ""


def slot_of(state, device: str) -> int | None:
    """The slot `device` stands in, None while it is in none."""
    return getattr(state, f"{device}_slot")


def device_in(state, slot: int) -> str | None:
    """The device standing in `slot`, if any."""
    return next((device for device in DEVICES
                 if slot_of(state, device) == slot), None)


def contents(state, slot: int) -> str:
    """What `slot` is to hold: a device, a load name or "" for nothing."""
    return device_in(state, slot) or state.deck.get(str(slot), "")


def problems(state, loaded: dict, *, ignore: tuple[str, ...] = ()
             ) -> list[str]:
    """What is wrong with the deck, as sentences: a labware the robot session
    should hold and does not, or one it holds where a device stands.
    `loaded` is the session's labware by slot (`labware.loaded_labware`);
    load names in `ignore` (the manual tip's rack, which stands in the air)
    are not looked at."""
    found = [refusal(device, slot_of(state, device)) for device in DEVICES
             if slot_of(state, device) is not None
             and refusal(device, slot_of(state, device))]
    for slot in sorted(map(int, state.deck)):
        wanted = state.deck[str(slot)]
        device = device_in(state, slot)
        if device is not None:
            found.append(f"Slot {slot} holds both the {NAMES[device].lower()} "
                         f"and {wanted}.")
            continue
        entry = loaded.get(str(slot))
        if entry is not None and entry.load_name in ignore:
            # The manual tip's rack took the slot in the robot session: by
            # design, and gone with a new one.
            continue
        if entry is None or entry.load_name != wanted:
            found.append(f"Slot {slot}: {wanted} is not loaded.")
    for device in DEVICES:
        slot = slot_of(state, device)
        entry = loaded.get(str(slot)) if slot is not None else None
        if (entry is not None and entry.load_name not in ignore
                and str(slot) not in state.deck):
            found.append(f"Slot {slot}: the robot holds {entry.load_name} "
                         f"where the {NAMES[device].lower()} stands.")
    return found
