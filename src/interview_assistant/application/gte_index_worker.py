"""Keep native model initialization outside the Qt interpreter on Windows."""

from time import sleep

from ..knowledge.project_registry import ProjectPackRegistry
from ..session.process_owner import spawn_process
from .process_lifecycle import ProcessState, SessionProcessLifecycle


def _build(stop, pipe, paths, projects, verified):
    from .gte_preparation import prepare_gte_projects

    def check():
        if stop.is_set():
            raise InterruptedError

    def notify(kind, *values):
        check()
        pipe.send((kind, values))
        # Wait for the owner's priority checkpoint before doing the next batch.
        while not pipe.poll(0.05):
            check()
        if pipe.recv() is not True:
            raise InterruptedError

    def progress(done, total):
        previous = verified.get(projects[done - 1]) if done else None
        notify("progress", done, total, previous)

    try:
        result = prepare_gte_projects(
            paths, projects, verified=verified, check_cancelled=check, report_progress=progress, index_only=True,
            report_vectors=lambda *args: notify("vectors", *args),
            report_current=lambda ready: notify("current", ready, verified.get(projects[0])),
        )
        pipe.send(("finished", result))
    except InterruptedError:
        return


def prepare_offscreen(paths, projects, *, verified, check_cancelled, report_progress, report_current,
                      report_vectors):
    """Relay only verified index metadata and progress. Never transfer a model or a project body."""
    from .gte_preparation import _VerifiedIndex

    def remember(project, record):
        if record is None:
            verified.pop(project, None)
        elif isinstance(record, _VerifiedIndex):
            verified[project] = record
        else:
            raise ValueError("Invalid index verification result")

    registry = ProjectPackRegistry(paths)
    cached = {p: verified[p] for p in projects if p in verified}
    if len(cached) == len(projects):
        for project in projects:
            check_cancelled()
            try:
                current = cached[project].current(registry, project)
            except (OSError, ValueError, RuntimeError):
                current = False
            if not current:
                break
        else:
            report_current(True)
            report_progress(len(projects), len(projects))
            return len(projects), 0

    lifecycle = SessionProcessLifecycle(lambda: spawn_process(_build, paths, projects, cached))
    try:
        if not lifecycle.start():
            raise RuntimeError("GTE index worker unavailable")
        owner = lifecycle.worker
        pipe = owner.connection
        while True:
            check_cancelled()
            if not pipe.poll(0.05):
                if not owner.process.is_alive() and not pipe.poll():
                    raise RuntimeError("GTE index worker ended unexpectedly")
                continue
            kind, args = pipe.recv()
            check_cancelled()
            if kind == "vectors":
                report_vectors(*args)
            elif kind == "current":
                ready, record = args
                remember(projects[0], record)
                report_current(ready)
            elif kind == "progress":
                done, total, record = args
                if done:
                    remember(projects[done - 1], record)
                report_progress(done, total)
            elif kind == "finished":
                return args
            else:
                raise ValueError("Unexpected index progress")
            check_cancelled()
            pipe.send(True)
    except EOFError as error:
        raise RuntimeError("GTE index worker disconnected") from error
    finally:
        lifecycle.full_exit()
        while lifecycle.state is ProcessState.STOPPING:
            lifecycle.tick()
            if lifecycle.worker is not None:
                sleep(0.01)
        if lifecycle.worker is not None:
            lifecycle.retry_stop()
        if lifecycle.worker is not None or lifecycle.forced:
            raise RuntimeError("GTE index worker release unconfirmed")
