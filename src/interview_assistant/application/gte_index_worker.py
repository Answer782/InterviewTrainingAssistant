"""Keep native model initialization outside the Qt interpreter on Windows."""

from time import sleep
from zipfile import BadZipFile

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
    from .gte_preparation import _IndexReleaseError, _VerifiedIndex, check_existing_index

    def remember(project, record):
        if record is None:
            verified.pop(project, None)
        elif isinstance(record, _VerifiedIndex):
            verified[project] = record
        else:
            raise ValueError("Invalid index verification result")

    rejected = set()

    def accept_result(project, record):
        # A portable catalog can change between child verification and receipt
        # even when no UI invalidation has reached this preparation thread.
        if isinstance(record, _VerifiedIndex) and getattr(paths, "portable", False):
            try:
                valid = record.current(ProjectPackRegistry(paths), project, check_cancelled)
            except InterruptedError:
                raise
            except (OSError, ValueError, RuntimeError):
                valid = False
            if not valid:
                rejected.add(project)
                record = None
        remember(project, record)

    registry = ProjectPackRegistry(paths)
    cached = {p: verified[p] for p in projects if p in verified}
    if len(cached) == len(projects):
        # Publish the selected project's result immediately after its own
        # verification, not after unrelated project reads.
        for project in reversed(projects):
            check_cancelled()
            try:
                current = cached[project].current(registry, project, check_cancelled)
            except InterruptedError:
                raise
            except (OSError, ValueError, RuntimeError):
                current = False
            if not current:
                break
        else:
            check_cancelled()
            report_current(True)
            report_progress(len(projects), len(projects))
            return len(projects), 0

    elif len(projects) == 1:
        # Single-project admission with an existing index needs no other
        # process until standby. Native model loading stays in the child.
        project = projects[0]
        try:
            record = check_existing_index(registry, project, check_cancelled)
        except InterruptedError:
            raise
        except (OSError, ValueError, RuntimeError, MemoryError, KeyError, TypeError, OverflowError, BadZipFile):
            record = None
        if record is not None:
            check_cancelled()
            remember(project, record)
            report_current(True)
            report_progress(1, 1)
            return 1, 0

    check_cancelled()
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
                accept_result(projects[0], record if ready else None)
                report_current(ready and projects[0] in verified)
            elif kind == "progress":
                done, total, record = args
                if done > 1:
                    # The first project was already checked by "current".
                    accept_result(projects[done - 1], record)
                report_progress(done, total)
            elif kind == "finished":
                ready, failed = args
                return ready - len(rejected), failed + len(rejected)
            else:
                raise ValueError("Unexpected index progress")
            check_cancelled()
            pipe.send(True)
    except EOFError as error:
        raise RuntimeError("GTE index worker disconnected") from error
    finally:
        try:
            release_index_worker(lifecycle)
        except Exception as error:
            raise _IndexReleaseError(lifecycle) from error
        if lifecycle.worker is not None or lifecycle.forced:
            raise _IndexReleaseError(lifecycle)


def release_index_worker(lifecycle):
    """Observe the original STOP, including any force accepted by its retry."""
    for retry in (False, True):
        if retry:
            lifecycle.retry_stop()
        else:
            lifecycle.full_exit()
        while lifecycle.state is ProcessState.STOPPING:
            lifecycle.tick()
            if lifecycle.state is ProcessState.STOPPING:
                sleep(0.01)
        if lifecycle.worker is None:
            return
