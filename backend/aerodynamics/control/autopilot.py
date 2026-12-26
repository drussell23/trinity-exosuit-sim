# File: backend/aerodynamics/control/autopilot.py

import asyncio
import math
import threading
from decimal import Decimal
import time
import logging
from typing import Any, Dict, List, Optional, Type, Union, Callable 

# Import the four subsystems. Adjust these imports if your file locations differ. 
from .sensor import Sensor 
from .guidance import Guidance 
from .controller import Controller 
from .actuator import Actuator 
from .errors import ActuatorError, AutopilotError, ControllerError, GuidanceError, SensorError


# ----------------------------------------------------------------------
# Autopilot Class
# ----------------------------------------------------------------------

class Autopilot:
    def __init__(
        self,
        sensor: Sensor,
        guidance: Guidance,
        controller: Controller,
        actuator: Actuator,
        enable_logging: bool = True,
        enable_history: bool = False,
    ) -> None:
        # Validate injected subsystems
        if not isinstance(sensor, Sensor):
            raise TypeError(f"Expected Sensor instance, got {type(sensor)}")
        if not isinstance(guidance, Guidance):
            raise TypeError(f"Expected Guidance instance, got {type(guidance)}")
        if not isinstance(controller, Controller):
            raise TypeError(f"Expected Controller instance, got {type(controller)}")
        if not isinstance(actuator, Actuator):
            raise TypeError(f"Expected Actuator instance, got {type(actuator)}")

        self._sensor = sensor
        self._guidance = guidance
        self._controller = controller
        self._actuator = actuator

        self._last_time: Optional[float] = None
        # Run-loop signals (thread-safe): stop is a latch; resume is set unless paused
        self._stop_event = threading.Event()
        self._resume_event = threading.Event()
        self._resume_event.set()

        # History stores a list of dicts, one per step
        self._history_enabled = enable_history
        self._history: List[Dict[str, Any]] = []

        # Logging is per instance: a silent instance writes to its own disabled child
        # logger, so it never silences the shared logger other instances use.
        shared = logging.getLogger(self.__class__.__name__)
        if not enable_logging:
            self.logger = shared.getChild("silent")
            self.logger.disabled = True
        else:
            self.logger = shared
            if not shared.hasHandlers():
                handler = logging.StreamHandler()
                handler.setFormatter(logging.Formatter("[%(asctime)s][%(name)s][%(levelname)s] %(message)s",
                                                       datefmt="%H:%M:%S"))
                shared.addHandler(handler)
                shared.setLevel(logging.INFO)

        self.logger.info("Autopilot instance created.")
        if enable_history:
            self.logger.info("History tracking is ENABLED.")

    # ------------------------------------------------------------------
    # Properties & Setters for runtime swapping
    # ------------------------------------------------------------------

    @property
    def sensor(self) -> Sensor:
        return self._sensor

    @sensor.setter
    def sensor(self, new_sensor: Sensor) -> None:
        if not isinstance(new_sensor, Sensor):
            raise TypeError(f"Expected Sensor instance, got {type(new_sensor)}")
        self._sensor = new_sensor
        self.logger.info("Sensor subsystem has been swapped at runtime.")

    @property
    def guidance(self) -> Guidance:
        return self._guidance

    @guidance.setter
    def guidance(self, new_guidance: Guidance) -> None:
        if not isinstance(new_guidance, Guidance):
            raise TypeError(f"Expected Guidance instance, got {type(new_guidance)}")
        self._guidance = new_guidance
        self.logger.info("Guidance subsystem has been swapped at runtime.")

    @property
    def controller(self) -> Controller:
        return self._controller

    @controller.setter
    def controller(self, new_controller: Controller) -> None:
        if not isinstance(new_controller, Controller):
            raise TypeError(f"Expected Controller instance, got {type(new_controller)}")
        self._controller = new_controller
        self.logger.info("Controller subsystem has been swapped at runtime.")

    @property
    def actuator(self) -> Actuator:
        return self._actuator

    @actuator.setter
    def actuator(self, new_actuator: Actuator) -> None:
        if not isinstance(new_actuator, Actuator):
            raise TypeError(f"Expected Actuator instance, got {type(new_actuator)}")
        self._actuator = new_actuator
        self.logger.info("Actuator subsystem has been swapped at runtime.")

    # ------------------------------------------------------------------
    # History‐tracking methods
    # ------------------------------------------------------------------

    def enable_history(self, enabled: bool = True) -> None:
        """
        Turn history‐tracking on or off.

        If enabled, each call to step() will append a dictionary:
            { "timestamp": float, "dt": float, "state": Any, "reference": dict, "control": dict }
        to internal self._history.
        """
        self._history_enabled = bool(enabled)
        if self._history_enabled:
            self.logger.info("History tracking ENABLED.")
        else:
            self.logger.info("History tracking DISABLED.")
            self._history.clear()

    def clear_history(self) -> None:
        """Erase any stored history entries."""
        self._history.clear()
        self.logger.debug("History cleared.")

    def get_history(self) -> List[Dict[str, Any]]:
        """Return a shallow copy of the internal history list."""
        return list(self._history)

    # ------------------------------------------------------------------
    # Pause / Resume / Stop methods
    # ------------------------------------------------------------------

    def pause(self) -> None:
        """Pause a running run() loop before its next step, until resume() or stop()."""
        self._resume_event.clear()
        self.logger.info("Pause requested.")

    def resume(self) -> None:
        """Resume a paused run() loop."""
        self._resume_event.set()
        self.logger.info("Resuming from pause.")

    def stop(self) -> None:
        """Stop the run() loop: wakes it from a pause or from its wait between steps."""
        self._stop_event.set()
        self._resume_event.set()
        self.logger.info("Stop requested.")

    @property
    def is_paused(self) -> bool:
        return not self._resume_event.is_set()

    # ------------------------------------------------------------------
    # Core step() method
    # ------------------------------------------------------------------

    def _elapsed_since_last_step(self, now: float) -> float:
        """Time since the previous step; 0 on the first step or if the clock went backwards."""
        last, self._last_time = self._last_time, now
        if last is None:
            return 0.0
        if now < last:
            self.logger.warning(f"Negative dt detected ({now - last:.6f}); clamping to 0.")
            return 0.0
        return now - last

    def _stage(self, error_type: Type[AutopilotError], label: str, call: Callable[[], Any], expect_dict: bool = True) -> Any:
        """
        Run one pipeline stage. Its own subsystem error passes through unchanged; any
        other failure becomes that subsystem's error, chained to the original cause.
        """
        try:
            result = call()
        except error_type:
            raise
        except Exception as e:
            self.logger.error(f"{label} failed: {e}")
            raise error_type(f"{label} failure: {e}") from e
        if expect_dict and not isinstance(result, dict):
            raise error_type(f"{label} returned {type(result).__name__}, expected a dict.")
        return result

    def step(self, current_time: Optional[float] = None) -> Dict[str, Any]:
        """One sense -> guide -> control -> actuate cycle; returns what it did."""
        now = current_time if (current_time is not None) else time.time()
        dt = self._elapsed_since_last_step(now)
        state = self._stage(SensorError, "Sensor.read_state()", self._sensor.read_state)
        reference = self._stage(GuidanceError, "Guidance.get_reference()",
                                lambda: self._guidance.get_reference(state=state, dt=dt))
        control_commands = self._stage(ControllerError, "Controller.compute_control()",
                                       lambda: self._controller.compute_control(state=state, reference=reference, dt=dt))
        self._stage(ActuatorError, "Actuator.apply()", lambda: self._actuator.apply(control_commands), expect_dict=False)
        self.logger.debug(f"step() → dt: {dt:.6f}, state: {state}, reference: {reference}, control: {control_commands}")
        step_data = {"timestamp": now, "dt": dt, "state": state, "reference": reference, "control": control_commands}
        if self._history_enabled:
            self._history.append(step_data)
        return step_data

    # ------------------------------------------------------------------
    # Main run() loop
    # ------------------------------------------------------------------

    def _ready_for_step(self, i: int, total_steps: int) -> bool:
        """Block while paused (no polling); False once a stop has been requested."""
        if not self._resume_event.is_set():
            self.logger.info("Autopilot is paused.")
        self._resume_event.wait()
        if self._stop_event.is_set():
            self.logger.info(f"Run stopped early at step {i}/{total_steps}.")
            return False
        return True

    def _after_step(self, step_data: Dict[str, Any], i: int, total_steps: int,
                    log_every_n: Optional[int], on_step_callback) -> None:
        if log_every_n and (i % log_every_n == 0):
            self.logger.info(
                f"[Step {i+1}/{total_steps}] dt={step_data['dt']:.4f}s, state={step_data['state']}, "
                f"reference={step_data['reference']}, control={step_data['control']}"
            )
        if on_step_callback:
            try:
                on_step_callback(step_data, i)
            except Exception as e:
                self.logger.warning(f"on_step_callback raised exception: {e}")

    def run(
        self,
        duration: float,
        rate_hz: float,
        log_every_n: Optional[int] = None,
        on_step_callback: Optional[Callable[[Dict[str, Any], int], None]] = None,
    ) -> None:
        """
        Step at rate_hz for duration seconds of wall-clock time. pause(), resume() and
        stop() may be called from any thread; stop() takes effect immediately, even
        mid-wait. A step failure ends the run.
        """
        for name, value in (("rate_hz", rate_hz), ("duration", duration)):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value!r}.")
        self._stop_event.clear()
        self._resume_event.set()
        # Steps as the decimal numbers given: 0.145 s at 200 Hz is 29 steps, not the
        # 28 that the binary product 28.999999999999996 would truncate to.
        period, total_steps = 1.0 / rate_hz, math.floor(Decimal(repr(duration)) * Decimal(repr(rate_hz)))
        self.logger.info(f"Starting run: duration={duration:.3f}s, rate={rate_hz:.1f}Hz, total_steps={total_steps}")
        for i in range(total_steps):
            if not self._ready_for_step(i, total_steps):
                break
            t_start = time.time()
            try:
                step_data = self.step(current_time=t_start)
            except AutopilotError as e:
                self.logger.error(f"AutopilotError at step {i}: {e}")
                break
            self._after_step(step_data, i, total_steps, log_every_n, on_step_callback)
            if self._stop_event.wait(max(0.0, period - (time.time() - t_start))):
                self.logger.info(f"Run stopped early at step {i + 1}/{total_steps}.")
                break
        self.logger.info("Run completed or terminated.")

    async def run_async(self, *args, **kwargs) -> None:
        """
        Awaitable run(): the loop runs in a worker thread, so the event loop stays free.
        Cancelling the awaiting task stops the loop too.
        """
        try:
            await asyncio.to_thread(self.run, *args, **kwargs)
        except asyncio.CancelledError:
            self.stop()
            raise

    # ------------------------------------------------------------------
    # Context‐manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "Autopilot":
        """
        Called when entering a `with … as auto:` block. Resets timing.
        """
        self._last_time = None
        self._stop_event.clear()
        self._resume_event.set()
        if self._history_enabled:
            self._history.clear()
        self.logger.debug("__enter__(): Autopilot context initialized.")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        """
        Called when exiting a `with` block. Attempt cleanup if needed.
        """
        # For now, just log. In a real system, you might close hardware connections, etc.
        self.logger.debug("__exit__(): Autopilot context exiting.")
        if exc_type:
            self.logger.error(f"Exception in context: {exc_type}, {exc_value}")
        # Do not suppress exceptions; let them propagate
        return False

    # ------------------------------------------------------------------
    # Utility: Reset internal timers and history
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """
        Reset the autopilot’s internal timebase and history.
        Future calls to step() will treat the next iteration as dt=0.
        """
        self._last_time = None
        if self._history_enabled:
            self._history.clear()
        self.logger.info("Autopilot timers and history have been reset.")
