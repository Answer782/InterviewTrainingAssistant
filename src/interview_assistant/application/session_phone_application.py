"""Keep the phone listener and its role tokens for the desktop lifetime."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

from ..web.session_phone_server import RECEIPT_COMMANDS, load_or_create_role_tokens
from .session_host import _PhoneListenerOwner

_PHONE_CALL_LIMIT = 8
_READ_SECONDS = 2
_COMMAND_SECONDS = 16


@dataclass(frozen=True, slots=True)
class PhoneSceneCall:
    request_id: str
    session_id: str
    operation: str
    payload: dict
    response: Future
    dispatch: Future | None = None


class ApplicationPhone(_PhoneListenerOwner):
    """Server loop owns sockets; the scene owns all data and command decisions."""

    def __init__(self, paths, settings, *, address_reader=None, phone_factory=None):
        self._paths = paths
        self._settings = settings
        self._scene_state = ("", "")  # Active scene, or original ID while recovery is pending.
        self._requests: Queue[PhoneSceneCall] = Queue(maxsize=_PHONE_CALL_LIMIT)
        self._stop = Event()
        self._done = Event()
        self._loop = None
        self._status = {"kind": "phone", "status": "starting", "mode": settings.effective_phone_start_mode}
        self._activity = {}
        self._failure = ""
        self._closed = False
        self._address_reader = address_reader
        self._phone_factory = phone_factory
        self._thread = Thread(target=self._run, name="application-phone", daemon=True)
        self._thread.start()

    @property
    def status(self):
        return self._status

    @property
    def activity(self):
        return self._activity

    @property
    def failure(self):
        return self._failure

    def _run(self):
        try:
            asyncio.run(self._main())
        finally:
            self._done.set()

    async def _main(self):
        self.settings = self._settings
        self.stop_requested = self._stop.is_set
        self.user_ended = None
        self.ready = True
        self._init_phone_listener()
        self.tokens_factory = self._load_tokens
        if self._address_reader is not None:
            self.address_reader = self._address_reader
        if self._phone_factory is not None:
            self.phone_factory = self._phone_factory
        self._call_tasks = {}
        self._control_task = None
        self._control_action = None
        self._pending_control = None
        self._exit = asyncio.Event()
        self._loop = asyncio.get_running_loop()
        if self.stop_requested():
            self._closed = True
            return
        try:
            await self._configure()
            while not self.stop_requested():
                self._activity = self.phone.browser_activity() if self.phone is not None else {}
                try:
                    await asyncio.wait_for(self._exit.wait(), 0.5)
                except TimeoutError:
                    pass
        finally:
            self._retire_scene()
            if self._control_task is not None:
                self._control_task.cancel()
                await asyncio.gather(self._control_task, return_exceptions=True)
            try:
                await self._stop_phone(closing_session=True)
            except Exception:
                self._failure = "PHONE-STOP"
            else:
                self._closed = True

    def send(self, event):
        if event.get("kind") == "phone":
            self._status = event

    def _load_tokens(self):
        self.pair_path = self._paths.mobile_role_pair_file
        return load_or_create_role_tokens(
            self._paths.mobile_viewer_token_file, self._paths.mobile_controller_token_file,
            legacy_path=self._paths.mobile_web_token_file, pair_path=self.pair_path,
        )

    def error(self, code, _error, *, fatal=False):
        self._failure = code

    def _phone_server_options(self):
        return {"active_session_id": self._phone_receipt_session}

    def _phone_receipt_session(self):
        return self._requested_scene

    def _notify(self, callback, *args):
        loop = self._loop
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(callback, *args)
            except RuntimeError:
                pass

    @property
    def _requested_scene(self):
        return self._scene_state[0]

    def set_scene(self, session_id, *, recovering_session_id=""):
        state = (session_id, "" if session_id else recovering_session_id)
        if self._scene_state != state:
            # Publish revocation and the optional proof together. An explicit
            # END during recovery must invalidate the previous idle snapshot.
            self._scene_state = state
            self._notify(self._retire_scene)

    def _retire_scene(self):
        if self.phone is not None:
            self.phone.retire_scene()
        self._retire_projections()

    def _retire_projections(self):
        for task in self._call_tasks.values():
            task.cancel()
        self._call_tasks.clear()

    async def _stop_phone(self, *, closing_session=False):
        try:
            await super()._stop_phone(closing_session=closing_session)
        finally:
            # Cancelling the HTTP observers leaves the shared IPC read alive.
            # A manual restart must not adopt it, even in the same scene.
            self._retire_projections()

    def configure(self, settings):
        self._settings = settings
        self._notify(self._start_control, "configure")

    async def _configure(self):
        self.settings = self._settings
        mode = self.settings.effective_phone_start_mode
        if mode == "disabled":
            await self._stop_phone()
        elif self.phone is not None and self.phone.endpoints:
            # A change of mode on the same listener must update the private
            # desktop status even when starting would be a no-op.
            await self.refresh_phone_info()
        elif mode == "auto":
            self._start_phone()
        else:
            self._publish_phone_off()

    def command(self, action):
        self._notify(self._start_control, action)

    def _start_control(self, action):
        if self.stop_requested():
            return
        if self._control_task is None or self._control_task.done():
            self._control_action = action
            self._control_task = asyncio.create_task(self._control(action))
        elif action not in {self._control_action, "phone_connection", "configure"}:
            self._pending_control = action

    async def _control(self, action):
        try:
            if action == "configure":
                await self._configure()
            elif action == "phone_connection":
                await self.refresh_phone_info()
            elif action == "phone_start":
                self._start_phone()
            elif action == "phone_stop" and self.settings.effective_phone_start_mode == "manual":
                await self._stop_phone()
            elif action == "phone_rotate_tokens":
                async with self._phone_refresh_lock:
                    previous = self.phone_info
                    if self.phone is not None and self.phone.endpoints:
                        self._publish_phone("rotating")
                    result = await self._rotate_phone_tokens(self._phone_scope())
                    if not result["accepted"]:
                        if previous is not None:
                            self.phone_info = previous
                            self.send(previous)
                        self._failure = result["error"]
        except Exception:
            self._failure = "PHONE-STOP" if action == "phone_stop" else "PHONE-START"
        finally:
            if not self.stop_requested():
                if self._settings is not self.settings:
                    self._loop.call_soon(self._start_control, "configure")
                elif self._pending_control is not None:
                    pending, self._pending_control = self._pending_control, None
                    self._loop.call_soon(self._start_control, pending)

    def request_close(self):
        self._stop.set()
        self.set_scene("")
        self._notify(lambda: self._exit.set())

    def stop_status(self, deadline):
        if self._done.is_set():
            return "closed" if self._closed else "unconfirmed"
        return "pending" if monotonic() < deadline else "unconfirmed"

    def next_request(self):
        while True:
            try:
                call = self._requests.get_nowait()
            except Empty:
                return None
            # Only one side can claim the queued screenshot or expire it.
            if call.dispatch is None or call.dispatch.set_running_or_notify_cancel():
                return call

    async def _call_scene(self, session, operation, payload, seconds):
        if session != self._requested_scene or self.stop_requested():
            return None
        response = Future()
        dispatch = Future() if operation == "command" and payload.get("command") in RECEIPT_COMMANDS else None
        call = PhoneSceneCall(uuid4().hex, session, operation, payload, response, dispatch)
        try:
            self._requests.put_nowait(call)
        except Full:
            return None
        reply = asyncio.wrap_future(response)
        try:
            if dispatch is not None:
                done, _ = await asyncio.wait((reply,), timeout=seconds)
                if not done and dispatch.cancel():
                    return None
                # Once claimed, a delayed IPC reply is not a refusal. Give
                # that same operation one bounded grace period, never retry it.
            return await asyncio.wait_for(reply, seconds)
        except TimeoutError:
            return {"error": "receipt_unconfirmed"} if dispatch is not None else None
        finally:
            response.cancel()

    async def _projection(self, operation):
        session, recovering = self._scene_state
        if not session:
            if operation == "transcripts":
                return {"session_id": "", "transcripts": ()}
            idle = {"session_id": "", "phase": "等待开始本场", "scene_idle": True}
            if operation == "reader" and recovering:
                idle.update(phase="recovering", recovering_session_id=recovering)
            return idle
        key = (session, operation)
        task = self._call_tasks.get(key)
        if task is None or task.done():
            task = self._call_tasks[key] = asyncio.create_task(self._call_scene(
                session, operation, {}, _READ_SECONDS,
            ))
        try:
            result = await asyncio.shield(task)
        finally:
            if task.done() and self._call_tasks.get(key) is task:
                self._call_tasks.pop(key)
        # No IPC reply does not revoke a live scene. Only the desktop can
        # withdraw it, including while this exact read was awaiting the worker.
        if result is None and session == self._requested_scene:
            return {"session_id": session, "error": "scene_busy"}
        if session != self._requested_scene or result is None or result.get("session_id") != session:
            return {"session_id": "", "phase": "等待开始本场", "transcripts": ()}
        return result

    def _reader_snapshot(self):
        return self._projection("reader")

    def _controller_snapshot(self):
        return self._projection("controller")

    def phone_transcripts(self):
        return self._projection("transcripts")

    async def _phone_command(self, payload):
        result = await self._call_scene(payload["session_id"], "command", payload, _COMMAND_SECONDS)
        if result is not None:
            return result
        error = "scene_busy" if self._requested_scene == payload["session_id"] else "stale_session"
        return {"accepted": False, "error": error}
