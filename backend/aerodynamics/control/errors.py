"""
Autopilot error types, shared by every control subsystem.

They live in their own module so the subsystems (sensor, guidance, controller,
actuator) and the Autopilot that composes them can all import them without
importing each other.
"""
from typing import Any, Dict, Optional, Tuple


def _render(name: str, value: Any) -> str:
    return f"{value:.6f}" if name == "dt" and isinstance(value, (int, float)) else repr(value)


class AutopilotError(Exception):
    """A message, an optional numeric code, and the context the subsystem recorded."""

    DEFAULT_MESSAGE = "Autopilot error"
    FIELDS: Tuple[str, ...] = ()  # named context this subsystem records, in display order

    def __init__(
        self,
        message: str = "",
        code: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
        **fields: Any,
    ):
        unexpected = sorted(set(fields) - set(self.FIELDS))
        if unexpected:
            raise TypeError(f"{type(self).__name__} got unexpected context {unexpected}")
        self.message = message or self.DEFAULT_MESSAGE
        super().__init__(self.message)
        self.code = code
        self.context = dict(context or {})
        for name in self.FIELDS:
            setattr(self, name, fields.get(name))

    def __str__(self) -> str:
        parts = [] if self.code is None else [f"[Code {self.code}]"]
        parts.append(self.message)
        details = [(name, getattr(self, name)) for name in self.FIELDS] + list(self.context.items())
        parts += [f"({name}={_render(name, value)})" for name, value in details if value is not None]
        return " ".join(parts)


class SensorError(AutopilotError):
    DEFAULT_MESSAGE = "Sensor subsystem error"
    FIELDS = ("sensor_name", "raw_data", "state")


class GuidanceError(AutopilotError):
    DEFAULT_MESSAGE = "Guidance subsystem error"
    FIELDS = ("state", "dt", "reference")


class ControllerError(AutopilotError):
    DEFAULT_MESSAGE = "Controller subsystem error"
    FIELDS = ("state", "reference", "control", "dt")


class ActuatorError(AutopilotError):
    DEFAULT_MESSAGE = "Actuator subsystem error"
    FIELDS = ("state", "reference", "control", "dt")
