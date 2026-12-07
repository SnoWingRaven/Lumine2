"""Gymnasium environment for controlling an already-running Windows game.

The operator opens the game. Attach by process name for automatic focus, or
use the foreground window.
"""

import ctypes
from ctypes import wintypes
import atexit
import math
import os
import sys
import warnings
from numbers import Integral
import threading
import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from lumine2_client.env import windows_input as inputs
from lumine2_client.env.action_continuity import Observation


MOUSE_BUTTON_MAPPING = {"LMB": "left", "MMB": "middle", "RMB": "right"}
MAX_FRAME_AGE_SECONDS = 2


def _open_timer():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateWaitableTimerExW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR,
                                             wintypes.DWORD, wintypes.DWORD]
    kernel.CreateWaitableTimerExW.restype = wintypes.HANDLE
    kernel.SetWaitableTimer.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_longlong),
                                       wintypes.LONG, ctypes.c_void_p, ctypes.c_void_p,
                                       wintypes.BOOL]
    kernel.SetWaitableTimer.restype = wintypes.BOOL
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    # CREATE_WAITABLE_TIMER_HIGH_RESOLUTION; SYNCHRONIZE | TIMER_MODIFY_STATE.
    handle = kernel.CreateWaitableTimerExW(None, None, 0x2, 0x100002)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    return kernel, handle


class ActionTimer:
    """Event.wait-compatible, single-waiter timer owned by the environment.

    Native timed waits release the GIL. A 10ms timeout bounds checks of the
    existing Python stop Event; the timer itself wakes the thread at expiry.
    Timeout wakeups never re-arm the timer or extend its original deadline.
    close() serializes with a wait to avoid closing an in-use Windows handle.
    """

    def __init__(self):
        self._kernel = self._handle = None
        self._closed = False
        self._lock = threading.Lock()
        if sys.platform == "win32":
            try:
                self._kernel, self._handle = _open_timer()
            except OSError as exc:
                warnings.warn(f"High-resolution action timer unavailable; using Event.wait: {exc}",
                              RuntimeWarning, stacklevel=2)

    def wait(self, seconds, stop_event):
        if not math.isfinite(seconds):
            raise ValueError("Action wait must be finite")
        with self._lock:
            if self._closed:
                raise RuntimeError("Action timer is closed")
            if stop_event.is_set() or seconds <= 0:
                return stop_event.is_set()
            if self._handle is None:
                return stop_event.wait(seconds)
            # Negative relative due time, in 100ns units; one-shot timer.
            due = ctypes.c_longlong(-max(1, math.ceil(seconds * 10_000_000)))
            if not self._kernel.SetWaitableTimer(self._handle, ctypes.byref(due), 0,
                                                None, None, False):
                raise ctypes.WinError(ctypes.get_last_error())
            while not stop_event.is_set():
                result = self._kernel.WaitForSingleObject(self._handle, 10)
                if result == 0:  # WAIT_OBJECT_0
                    return stop_event.is_set()
                if result != 258:  # WAIT_TIMEOUT
                    raise ctypes.WinError(ctypes.get_last_error())
            return True

    def close(self):
        with self._lock:
            if self._handle is not None:
                if not self._kernel.CloseHandle(self._handle):
                    raise ctypes.WinError(ctypes.get_last_error())
                self._handle = None
            self._closed = True


class GeneralGameEnv(gym.Env):
    def __init__(self, obs_fps=5, action_fps=30, monitor_index=1,
                 *, stop_event=None, process_name=None, crop_to_window=True):
        super().__init__()
        if obs_fps <= 0 or action_fps < obs_fps:
            raise ValueError("Expected action_fps >= obs_fps > 0")
        self._enable_dpi_awareness()
        self.obs_fps = obs_fps
        self.action_fps = action_fps
        self.action_duration = 1 / action_fps
        self.max_frame_age_seconds = MAX_FRAME_AGE_SECONDS
        self._executing_realtime = False
        self._focus_wait_seconds = 0.0
        self._action_timer = None
        self.monitor_index = monitor_index
        self.crop_to_window = crop_to_window
        self._monitor_rect = self._get_monitor_rect(monitor_index)
        self._last_crop_size = None
        self.observation_space = spaces.Box(low=0, high=255, shape=(1080, 1920, 3), dtype=np.uint8)
        self.active_keys = set()
        # Wall-clock time each held key went down; drives tap-vs-hold handoff.
        self._key_pressed_at = {}
        # Keys classified as deliberate holds in the batch just executed.
        self.last_hold_keys = set()
        # Press duration for taps on the elastic timeline, in milliseconds.
        self.tap_ms = float(os.environ.get("LUMINE_TAP_MS", "90") or 90)
        # Held inputs can outlive a batch; never orphan one on interpreter exit.
        atexit.register(self._release_all_on_exit)
        self.frame_buffer = None
        self.frame_num = 0
        self.frame_captured_monotonic = None
        self.frame_captured_at_unix = None
        self.frame_lock = threading.Lock()
        self.running = True
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.capture_closed = threading.Event()
        self.capture_error = None
        self.capture_control = None
        self.capture_backend = None
        self.game_hwnd = None
        self.game_pid = None
        self.process_name = process_name
        try:
            self._init_capture()
        except BaseException:
            self.close()
            raise

    def _check_stop(self):
        if self.stop_event.is_set():
            raise KeyboardInterrupt
        if not self.running:
            raise RuntimeError("Environment is closed")

    def _wait(self, seconds):
        if self._executing_realtime and seconds > 0 and not self.stop_event.is_set():
            if self._action_timer is None:
                self._action_timer = ActionTimer()
            stopped = self._action_timer.wait(seconds, self.stop_event)
        else:
            stopped = self.stop_event.wait(max(0, seconds))
        if stopped:
            raise KeyboardInterrupt

    @staticmethod
    def _enable_dpi_awareness():
        if sys.platform != "win32":
            return
        try:
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                pass

    @staticmethod
    def _get_monitor_rect(monitor_index):
        if sys.platform != "win32":
            return (0, 0, 0, 0)
        try:
            import win32api
            monitors = win32api.EnumDisplayMonitors()
            if 1 <= monitor_index <= len(monitors):
                info = win32api.GetMonitorInfo(monitors[monitor_index - 1][0])
                return tuple(info["Monitor"])
        except Exception:
            pass
        return (0, 0, 0, 0)

    def _crop_frame_to_window(self, frame):
        if not self.crop_to_window or sys.platform != "win32":
            return frame
        try:
            import win32gui
            hwnd = (self.game_hwnd
                    if (self.game_hwnd and win32gui.IsWindow(self.game_hwnd))
                    else win32gui.GetForegroundWindow())
            if not hwnd or not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
                return frame
            # Use client area (excludes title bar & window borders) in physical screen coords.
            _, _, cw, ch = win32gui.GetClientRect(hwnd)
            if cw < 64 or ch < 64:
                return frame
            left, top = win32gui.ClientToScreen(hwnd, (0, 0))
            right, bottom = left + cw, top + ch
            mon_left, mon_top = self._monitor_rect[0], self._monitor_rect[1]
            try:
                import win32api
                hmon = win32api.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
                mon_rect = win32api.GetMonitorInfo(hmon)["Monitor"]
                mon_left, mon_top = mon_rect[0], mon_rect[1]
            except Exception:
                pass
            fh, fw = frame.shape[:2]
            x1 = max(0, min(fw, left - mon_left))
            y1 = max(0, min(fh, top - mon_top))
            x2 = max(0, min(fw, right - mon_left))
            y2 = max(0, min(fh, bottom - mon_top))
            if (x2 - x1) < 64 or (y2 - y1) < 64:
                return frame
            size = (x2 - x1, y2 - y1)
            if size != self._last_crop_size:
                self._last_crop_size = size
                print(f"Capture window crop updated: {size[0]}x{size[1]} "
                      f"(offset {x1},{y1} on {fw}x{fh} monitor)", flush=True)
            if x1 == 0 and y1 == 0 and x2 == fw and y2 == fh:
                return frame
            return frame[y1:y2, x1:x2].copy()
        except Exception:
            return frame

    CAPTURE_BACKENDS = ("auto", "wgc", "dxgi")

    def _capture_backend_choice(self):
        """Select the screen-capture backend from LUMINE_CAPTURE_BACKEND."""
        choice = os.environ.get("LUMINE_CAPTURE_BACKEND", "auto").strip().lower() or "auto"
        if choice not in self.CAPTURE_BACKENDS:
            warnings.warn(
                f"Unknown LUMINE_CAPTURE_BACKEND={choice!r}; expected one of "
                f"{', '.join(self.CAPTURE_BACKENDS)}. Using 'auto'."
            )
            choice = "auto"
        return choice

    def _init_capture(self):
        """Start monitor capture, falling back from WGC to DXGI desktop duplication.

        Windows Graphics Capture can fail with "Failed to convert item to
        `GraphicsCaptureItem`" on some Windows/driver combinations. DXGI desktop
        duplication reaches the same monitor frames through a different API, so
        it is used automatically when WGC cannot start. DXGI does not capture the
        hardware cursor; games that hide the cursor in-game are unaffected.
        """
        choice = self._capture_backend_choice()
        if choice in ("auto", "wgc"):
            try:
                self._init_capture_wgc()
                self.capture_backend = "wgc"
                return
            except Exception as exc:
                if choice == "wgc":
                    raise
                print(
                    f"Windows Graphics Capture unavailable ({type(exc).__name__}: {exc}); "
                    f"falling back to DXGI desktop duplication.",
                    flush=True,
                )
        self._init_capture_dxgi()
        self.capture_backend = "dxgi"

    def _init_capture_wgc(self):
        from windows_capture import WindowsCapture, Frame, InternalCaptureControl
        try:
            capture = WindowsCapture(cursor_capture=True, draw_border=False, monitor_index=self.monitor_index)
        except Exception:
            capture = WindowsCapture(cursor_capture=True, monitor_index=self.monitor_index)

        @capture.event
        def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
            try:
                self._store_frame(frame.convert_to_bgr().frame_buffer)
            except Exception as exc:
                self._capture_failed(exc)

        @capture.event
        def on_closed():
            self.capture_closed.set()

        self.capture_control = capture.start_free_threaded()

    def _init_capture_dxgi(self):
        """Capture the monitor with DXGI Desktop Duplication on a worker thread.

        ``NativeDxgiDuplication`` is an unsendable PyO3 class: the session must be
        created and used on one thread, so the whole session lives in the worker.
        """
        from windows_capture import DxgiDuplicationSession

        stop = threading.Event()
        ready = threading.Event()
        startup = {}

        class _DuplicationControl:
            def stop(self_inner):
                stop.set()

            def wait(self_inner, timeout=None):
                return stop.wait(timeout)

        def worker():
            try:
                session = DxgiDuplicationSession(self.monitor_index)
            except BaseException as exc:
                startup["error"] = exc
                ready.set()
                return
            first = True
            while not stop.is_set() and not self.stop_event.is_set():
                try:
                    frame = session.acquire_frame(timeout_ms=50)
                except BaseException:
                    # Access is lost on resolution or display-mode changes.
                    try:
                        session.recreate()
                        continue
                    except BaseException as exc:
                        startup.setdefault("error", exc)
                        self._capture_failed(exc)
                        ready.set()
                        return
                if frame is None:
                    continue
                try:
                    self._store_frame(frame.to_bgr())
                except BaseException as exc:
                    startup.setdefault("error", exc)
                    self._capture_failed(exc)
                    ready.set()
                    return
                if first:
                    first = False
                    ready.set()

        thread = threading.Thread(target=worker, name="dxgi-capture", daemon=True)
        thread.start()

        deadline = time.monotonic() + 5.0
        while not ready.is_set() and time.monotonic() < deadline and thread.is_alive():
            ready.wait(0.05)

        if "error" in startup:
            stop.set()
            raise RuntimeError(f"DXGI desktop duplication is unavailable: {startup['error']}") from startup["error"]
        if not ready.is_set():
            stop.set()
            raise RuntimeError("DXGI desktop duplication produced no frame within 5 seconds")

        self.capture_control = _DuplicationControl()
        print(f"Screen capture backend: DXGI desktop duplication (monitor {self.monitor_index})", flush=True)

    def _store_frame(self, frame):
        captured_monotonic, captured_at_unix = time.monotonic(), time.time()
        snapshot = frame.copy()
        with self.frame_lock:
            self.frame_buffer = snapshot
            self.frame_num += 1
            self.frame_captured_monotonic = captured_monotonic
            self.frame_captured_at_unix = captured_at_unix

    def _capture_failed(self, error):
        self.capture_error = error
        self.capture_closed.set()


    def _get_obs(self):
        return self._read_observation()[0]

    def _read_observation(self, *, check_age=True, after_frame_id=None,
                          captured_after=None, on_stale=None):
        self._check_stop()
        timeout = 10 if after_frame_id is None else self.max_frame_age_seconds
        deadline = time.monotonic() + timeout
        stale_reported = False
        while True:
            self._check_stop()
            if self.capture_error is not None:
                raise RuntimeError(f"Screen capture failed: {self.capture_error}") from self.capture_error
            if self.capture_closed.is_set():
                raise RuntimeError("Screen capture closed")
            stale_age = None
            with self.frame_lock:
                if (self.frame_buffer is not None and
                        (after_frame_id is None or self.frame_num > after_frame_id) and
                        (captured_after is None or
                         (self.frame_captured_monotonic is not None and
                          self.frame_captured_monotonic >= captured_after))):
                    captured = self.frame_captured_monotonic
                    if captured is None or self.frame_captured_at_unix is None:
                        raise RuntimeError("Screen capture frame has no capture timestamp")
                    age = max(0, time.monotonic() - captured)
                    if check_age and age > self.max_frame_age_seconds:
                        stale_age = age
                    else:
                        return self._crop_frame_to_window(self.frame_buffer.copy()), {
                            "observation_captured_at_unix": self.frame_captured_at_unix,
                            "observation_frame_id": self.frame_num,
                            "observation_age_ms": age * 1000,
                        }
            if stale_age is not None and not stale_reported:
                stale_reported = True
                if on_stale is not None:
                    on_stale()
                print(f"Screen capture frame is stale ({stale_age:.3f}s old); "
                      f"waiting up to {timeout:g}s for a fresh frame", flush=True)
            if time.monotonic() >= deadline:
                raise RuntimeError(f"No fresh screenshot received within {timeout:g} seconds")
            self._wait(0.01)

    def observe(self):
        """Return the newest healthy game frame and its capture timestamps."""
        self._check_stop()
        focus_changed = self.refocus_game_window() is True
        while True:
            focus_changed = (self._assert_game_focus() is True) or focus_changed
            after_frame_id = None
            captured_after = None
            if focus_changed:
                captured_after = time.monotonic()
                with self.frame_lock:
                    after_frame_id = self.frame_num
            observation = self._read_observation(after_frame_id=after_frame_id,
                                                 captured_after=captured_after,
                                                 on_stale=self._execute_no_op_action)
            if self._assert_game_focus() is not True:
                return observation
            # A frame taken before a manual switch back may show another app.
            focus_changed = True

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._check_stop()
        self._execute_no_op_action()
        if self.process_name:
            self._attach_game()
            self.refocus_game_window()
        import win32gui
        import win32process
        if not self.process_name:
            self.game_hwnd = win32gui.GetForegroundWindow()
            _, self.game_pid = win32process.GetWindowThreadProcessId(self.game_hwnd)
        if ctypes.windll.user32.GetKeyState(0x14) & 1:
            self.active_keys.add("capslock")
            try:
                self._set_key("capslock", True)
            finally:
                self._release_keys({"capslock"})
        self._set_key('shift', False)
        self._set_key('alt', False)
        if self.process_name:
            # Discard the terminal frame captured before focusing the game.
            with self.frame_lock:
                self.frame_buffer = None
        return self._get_obs()


    @staticmethod
    def _pid_image_name(pid):
        """Resolve a PID's executable name with limited-information rights.

        Used as a fallback because psutil can miss elevated, protected or
        otherwise restricted processes, even though their windows still exist.
        """
        import ctypes
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return None
            try:
                buffer = ctypes.create_unicode_buffer(1024)
                size = wintypes.DWORD(1024)
                if kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
                    return buffer.value.rsplit("\\", 1)[-1]
                return None
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return None

    def _attach_game(self, wait_seconds=15.0):
        """Bind to the target process's visible window, waiting for it to appear.

        A name match from psutil is not sufficient on its own: psutil can be
        blind to elevated or protected processes while their windows remain
        enumerable, so each visible window's owner is also resolved directly
        through the Win32 API.
        """
        import psutil
        import win32gui
        import win32process

        target = self.process_name.casefold()
        deadline = time.monotonic() + max(0.0, wait_seconds)
        announced = False

        while True:
            processes = set()
            for process in psutil.process_iter(['name']):
                try:
                    if (process.info['name'] or '').casefold() == target:
                        processes.add(process.pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

            windows = []

            def collect(hwnd, _):
                if not win32gui.IsWindowVisible(hwnd):
                    return True
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if pid in processes or (self._pid_image_name(pid) or '').casefold() == target:
                    windows.append((pid, hwnd))
                return True

            win32gui.EnumWindows(collect, None)
            if windows:
                pids = {pid for pid, _ in windows}
                if len(pids) > 1:
                    raise RuntimeError(
                        f"Multiple games match {self.process_name!r}; keep only one instance open"
                    )
                # Prefer the largest window when a process owns several.
                def area(item):
                    try:
                        left, top, right, bottom = win32gui.GetWindowRect(item[1])
                        return (right - left) * (bottom - top)
                    except Exception:
                        return 0

                self.game_pid, self.game_hwnd = max(windows, key=area)
                print(f"Attached to {self.process_name} (PID {self.game_pid}, "
                      f"hwnd=0x{self.game_hwnd:X})", flush=True)
                return

            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"No visible window for running game process {self.process_name!r} "
                    f"(waited {wait_seconds:.0f}s). Open the game and enter gameplay first."
                )
            if not announced:
                announced = True
                print(f"Waiting for a visible {self.process_name} window...", flush=True)
            time.sleep(0.5)

    def refocus_game_window(self):
        self._check_stop()
        if self.game_hwnd:
            import pywintypes
            import win32gui
            if not win32gui.IsWindow(self.game_hwnd):
                raise RuntimeError("The selected game window has closed")
            if win32gui.GetForegroundWindow() != self.game_hwnd:
                if win32gui.IsIconic(self.game_hwnd):
                    import win32con
                    win32gui.ShowWindow(self.game_hwnd, win32con.SW_RESTORE)
                focus_error = None
                try:
                    win32gui.SetForegroundWindow(self.game_hwnd)
                except pywintypes.error as exc:
                    # Windows may deny foreground activation even for a valid HWND.
                    focus_error = exc
                # Activation of another thread's window is asynchronous. Do not
                # interpret an immediate foreground check as a failed request.
                if self._wait_for_game_focus(2):
                    return True
                print("Could not focus the game automatically; switch to it within 10s "
                      "with Alt+Tab or a click. (Ctrl+F12 stops)", flush=True)
                if self._wait_for_game_focus(10):
                    return True
                foreground = win32gui.GetForegroundWindow()
                raise RuntimeError(
                    f"Unable to focus the game window: target HWND={self.game_hwnd}, "
                    f"title={win32gui.GetWindowText(self.game_hwnd)!r}; "
                    f"foreground HWND={foreground}, "
                    f"title={win32gui.GetWindowText(foreground)!r}. "
                    "Switch to the game when prompted, or rerun with --start-delay 5."
                ) from focus_error
        return False

    def _assert_game_focus(self):
        """Allow ten seconds to switch back, with held inputs released."""
        self._check_stop()
        if self.game_hwnd:
            import win32gui
            if not win32gui.IsWindow(self.game_hwnd):
                raise RuntimeError("The selected game window has closed")
            if win32gui.GetForegroundWindow() != self.game_hwnd:
                held_keys = self.active_keys.copy()
                started = time.monotonic()
                while True:
                    self._execute_no_op_action()
                    print("Game lost focus; input paused. Switch back within 10s. "
                          "(Ctrl+F12 stops)", flush=True)
                    if not self._wait_for_game_focus(10):
                        raise RuntimeError("Game focus was lost for 10 seconds; aborting input")
                    # Restore even a partly pressed slice before its caller
                    # resumes. Recheck each press in case focus is lost again.
                    for key in held_keys:
                        self._check_stop()
                        if (not win32gui.IsWindow(self.game_hwnd) or
                                win32gui.GetForegroundWindow() != self.game_hwnd):
                            break
                        self.active_keys.add(key)
                        self._set_key(key, True)
                    else:
                        break
                self._focus_wait_seconds += time.monotonic() - started
                print("Game focus restored; resuming.", flush=True)
                return True
        return False

    def _wait_for_game_focus(self, timeout):
        import win32gui
        deadline = time.monotonic() + timeout
        while True:
            self._check_stop()
            if not win32gui.IsWindow(self.game_hwnd):
                raise RuntimeError("The selected game window has closed")
            if win32gui.GetForegroundWindow() == self.game_hwnd:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._wait(min(0.05, remaining))

    def continuity_focus(self):
        """Identify the focused window without waiting or restoring any input."""
        import win32gui

        hwnd = win32gui.GetForegroundWindow()
        return hwnd if hwnd and (not self.game_hwnd or hwnd == self.game_hwnd) else None

    def continuity_observation(self, visual_feedback):
        """Read an immutable capture snapshot without refocusing or waiting."""
        if self.capture_closed.is_set() or self.capture_error is not None:
            return None
        with self.frame_lock:
            frame, frame_id, captured = self.frame_buffer, self.frame_num, self.frame_captured_monotonic
        if frame is None or captured is None:
            return None
        signature = ()
        if visual_feedback:
            import cv2

            thumb = cv2.resize(frame[:, :, :3], (20, 12), interpolation=cv2.INTER_AREA)
            signature = tuple(map(int, thumb.mean(axis=2).ravel()))
        return Observation(frame_id, captured, signature, frame.shape[:2])

    def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None):
        """Execute every slice of one batch, optionally keeping inputs held.

        No observation is captured here; the coordinator in run.py takes its
        own frames. Only the action worker owns input state while a batch is
        executing. on_batch_complete runs after the last slice, before any
        handoff checks or waiting. The handoff callback handles focus checks
        while it owns the inputs. If absent or false, all inputs are released.
        """
        retain_inputs = False
        try:
            self._assert_game_focus()
            self._executing_realtime = True
            for slice_action in action:
                self._execute_one_step(slice_action)
                if on_slice is not None:
                    on_slice(slice_action)
            if on_batch_complete is not None:
                on_batch_complete()
            if keep_inputs is None:
                self._check_realtime_input()
            else:
                retain_inputs = bool(keep_inputs())
        finally:
            self._executing_realtime = False
            if not retain_inputs:
                self._execute_no_op_action()

    def _set_key(self, key, pressed):
        if key in MOUSE_BUTTON_MAPPING:
            result = inputs.set_mouse_button(MOUSE_BUTTON_MAPPING[key], pressed)
        else:
            result = inputs.set_key(key.lower(), pressed)
        if result is False or result is None:
            raise RuntimeError(f"Input {'press' if pressed else 'release'} failed for {key!r}")
        if pressed:
            self._key_pressed_at.setdefault(key, time.monotonic())
        else:
            self._key_pressed_at.pop(key, None)
        return result

    def held_ms(self, key):
        """How long the key has been continuously held, in milliseconds."""
        started = self._key_pressed_at.get(key)
        return 0.0 if started is None else (time.monotonic() - started) * 1000.0

    def nudge_mouse(self, dx, dy):
        """Apply extra relative mouse motion during a batch handoff.

        Used to keep the camera moving at the model's last velocity while the
        next reply is still being computed, instead of freezing for the gap.
        """
        if not dx and not dy:
            return
        result = inputs.move_mouse(int(dx), int(dy))
        if result is False or result is None:
            raise RuntimeError("Input mouse movement failed")

    def _check_realtime_input(self):
        self._check_stop()
        if self._executing_realtime:
            self._assert_game_focus()

    def _execute_one_step(self, action):
        """Legacy fixed-cadence slice: 1/30 s, keys taken verbatim from the slice."""
        mouse, keys = action
        started = time.monotonic()
        focus_wait_before = self._focus_wait_seconds
        desired = {key if key in MOUSE_BUTTON_MAPPING else key.lower() for key in keys}
        deadline = (started + self.action_duration
                    + self._focus_wait_seconds - focus_wait_before)
        self._apply_slice(mouse, desired, deadline)

    def _apply_slice(self, mouse, desired, deadline):
        self._check_realtime_input()
        if (len(mouse) != 3 or any(isinstance(value, bool) or not isinstance(value, Integral)
                                   for value in mouse) or
                abs(mouse[0]) > 10_000 or abs(mouse[1]) > 10_000 or abs(mouse[2]) > 120):
            raise ValueError("Action mouse values must be bounded integers: dx/dy <= 10000, wheel <= 120")
        # Reserve the stop chord for the operator.
        if desired & {"ctrl", "ctrlleft", "ctrlright"}:
            desired.discard("f12")
        self._release_keys(self.active_keys - desired)
        # Real-time handoffs preserve held keys/buttons without sending a new
        # down event. Paused callers retain their existing repeat behavior.
        press_keys = desired - self.active_keys if self._executing_realtime else desired
        for key in press_keys:
            self._check_realtime_input()
            self.active_keys.add(key)
            self._set_key(key, True)
        x, y, wheel = mouse
        self._check_realtime_input()
        if x or y:
            result = inputs.move_mouse(x, y)
            if result is False or result is None:
                raise RuntimeError("Input mouse movement failed")
        if wheel:
            self._check_realtime_input()
            result = inputs.scroll(clicks=int(wheel))
            if result is False or result is None:
                raise RuntimeError("Input mouse wheel failed")
        # Scheduler lateness must not abort the batch or squeeze the remaining
        # slices into an expired deadline.
        self._wait(deadline - time.monotonic())

    @staticmethod
    def _normalise_keys(keys):
        return {key if key in MOUSE_BUTTON_MAPPING else key.lower() for key in keys}

    def classify_action(self, action):
        """Split a batch into persistent holds and one-shot taps.

        A key listed in every slice is a deliberate hold (walking, sprinting,
        charging an attack): it must stay down across slices and batches. A key
        listed in only some slices is a tap: it must produce one short press, and
        its duration must NOT be scaled with the step interval, or slow inference
        would turn every click into a charged attack.
        """
        if not action:
            return set(), {}
        first, last = {}, {}
        for index, (_mouse, keys) in enumerate(action):
            for key in self._normalise_keys(keys):
                first.setdefault(key, index)
                last[key] = index
        final = len(action) - 1
        holds = {key for key in first if first[key] == 0 and last[key] == final}
        return holds, {key: (first[key], last[key]) for key in first}

    def _execute_elastic(self, action, target_ms):
        """Execute one batch spread over the measured step interval.

        Slices become fractions of the real decision period instead of a fixed
        33 ms, so the camera moves continuously and holds never fall into a gap.
        Taps still get a short, unscaled press.
        """
        slices = len(action)
        slice_seconds = max(0.005, (target_ms / 1000.0) / slices)
        tap_seconds = self.tap_ms / 1000.0
        holds, spans = self.classify_action(action)
        self.last_hold_keys = holds
        start = time.monotonic()
        release_at = {}
        for key, (first_index, _last_index) in spans.items():
            if key in holds:
                release_at[key] = None
            else:
                release_at[key] = start + first_index * slice_seconds + tap_seconds
        for index, (mouse, _keys) in enumerate(action):
            now = time.monotonic()
            desired = {
                key for key, (first_index, _last_index) in spans.items()
                if first_index <= index
                and (release_at[key] is None or now < release_at[key])
            }
            self._apply_slice(mouse, desired, start + (index + 1) * slice_seconds)
        if time.monotonic() - start > 2.0:
            print(f"[timeline] batch {slices} slices over {target_ms:.0f} ms target", flush=True)

    def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None,
             target_ms=None):
        """Execute every slice of one batch, optionally keeping inputs held.

        No observation is captured here; the coordinator in run.py takes its
        own frames. Only the action worker owns input state while a batch is
        executing. on_batch_complete runs after the last slice, before any
        handoff checks or waiting. The handoff callback handles focus checks
        while it owns the inputs. If absent or false, all inputs are released.

        ``target_ms`` selects the elastic timeline: the batch is spread over
        that period instead of a fixed 200 ms, which keeps inputs continuous
        when inference is slower than the action window.
        """
        retain_inputs = False
        elastic = target_ms is not None and len(action) > 1
        try:
            self._assert_game_focus()
            self._executing_realtime = True
            if elastic:
                self._execute_elastic(action, target_ms)
            else:
                self.last_hold_keys = set()
                for slice_action in action:
                    self._execute_one_step(slice_action)
                    if on_slice is not None:
                        on_slice(slice_action)
            if elastic and on_slice is not None:
                for slice_action in action:
                    on_slice(slice_action)
            if on_batch_complete is not None:
                on_batch_complete()
            if keep_inputs is None:
                self._check_realtime_input()
            else:
                retain_inputs = bool(keep_inputs())
        finally:
            self._executing_realtime = False
            if not retain_inputs:
                self._execute_no_op_action()

    def _release_keys(self, keys):
        failures = {}
        for key in list(keys):
            for _ in range(3):
                try:
                    if self._set_key(key, False) is False:
                        raise RuntimeError(f"Input release failed for {key!r}")
                except Exception as exc:
                    failures[key] = exc
                else:
                    self.active_keys.discard(key)
                    failures.pop(key, None)
                    break
        if failures:
            raise RuntimeError(f"Failed to release inputs: {', '.join(sorted(failures))}") from next(iter(failures.values()))

    def _execute_no_op_action(self):
        self._release_keys(self.active_keys)

    def _release_all_on_exit(self):
        """Best-effort release so a process exit cannot leave keys held down.

        Held inputs bridge the inference gap between batches, so an abrupt
        interpreter shutdown (exception, atexit) must not orphan a key. A hard
        kill still cannot be handled; press the key once to clear it.
        """
        try:
            if self.active_keys:
                self._release_keys(set(self.active_keys))
        except BaseException:
            pass


    def close(self):
        self.running = False
        try:
            try:
                self._execute_no_op_action()
            finally:
                if self._action_timer is not None:
                    self._action_timer.close()
                    self._action_timer = None
        finally:
            if self.capture_control is not None:
                self.capture_control.stop()
                self.capture_control = None
