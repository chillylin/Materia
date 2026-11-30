"""The work folder: one run's checkpoints, in a folder that MaterIA owns.

A run keeps what must outlive one chunk (the sentences, their hashes, the scores
so far) in a work folder, so that an interrupted run resumes. The folder is
deleted when the run succeeds. Deleting is the dangerous part, so four rules hold:

1. MaterIA uses only a folder it can recognise as its own: a new folder, an empty
   one, or one holding its `stamp.json`. A folder holding anything else is
   refused, because a file in it might be the user's.
2. The work folder may not be, contain, or sit inside the output folder, and may
   not contain the input file or the lookup table.
3. At the end MaterIA deletes only the files it writes, by name. It removes the
   folder itself only if it created the folder; a user's empty folder (a fresh
   $TMPDIR) is left in place.
4. One run at a time: a lock file names the process that holds the folder and is
   touched every few seconds. A second run on the same folder is refused while
   the lock is alive. A lock whose process has gone (same computer), or which has
   not been touched for STALE_SECONDS (another computer, e.g. a requeued cluster
   job), is taken over.
"""

import datetime as _dt
import json
import os
import socket
import threading
import time
import uuid

from .tables import UserError

# Every file MaterIA writes into a work folder has an extension that begins with
# ".materia", which no spreadsheet program or text editor claims, so a double click
# does not open (and an editor's automatic save does not rewrite) a checkpoint. The
# one file meant to be opened is README_NAME, which says what the folder is.
STAMP = "stamp.materia"
STAMP_COPY = "stamp.materia-copy"
LOCK = "lock.materia"
PROBE = "clock_probe.materia"
README_NAME = "README - do not edit.txt"
README_TEXT = """\
This is a MaterIA work folder.

MaterIA keeps the scores of a run here while the run is working, so that an
interrupted run can continue where it stopped. MaterIA deletes this folder by
itself when the run has written its results.

Do not open, edit or move the files in this folder. They are not meant to be
read, and a changed file only makes MaterIA score those sentences again.
To see the sentences, run materia-split on your input file: it writes a normal
spreadsheet. The scores are in the results file when the run has finished.

You can delete this folder when no MaterIA run is using it. The next run then
starts from the beginning.
"""

HEARTBEAT_SECONDS = 15
STALE_SECONDS = 90

OWN_EXTENSION = ".materia"
OWN_SUFFIXES = (".tmp", ".partial")


def is_own(name):
    """True for a file name the pipeline itself writes into a work folder.

    Nothing else is ever deleted."""
    if name == README_NAME:
        return True
    for suffix in OWN_SUFFIXES:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return os.path.splitext(name)[1].startswith(OWN_EXTENSION)


def _real(path):
    return os.path.realpath(os.path.abspath(path))


def _inside(child, parent):
    """True if `child` is `parent` or lies anywhere below it (real paths)."""
    child, parent = _real(child), _real(parent)
    return child == parent or child.startswith(parent.rstrip(os.sep) + os.sep)


class WorkFolder:
    """The work folder of one run. Use open(), then release() and clean()."""

    def __init__(self, path, stamp, output_dir, protected_files=(), say=None):
        self.path = path
        self.say = say
        self.stamp = json.loads(json.dumps(stamp))
        self.output_dir = output_dir
        self.protected_files = [p for p in protected_files if p]
        self.created = False
        self.resumed = False
        self._lock = None

    # ------------------------------------------------------------------ open
    def open(self):
        """Claim the folder. Returns True if it holds a matching unfinished run."""
        self._check_overlap()
        self._create_or_find()
        try:
            self._acquire_lock()
        except BaseException:
            self._forget_if_created()
            raise
        try:
            self._check_contents_and_stamp()
        except BaseException:
            self.release()
            self._forget_if_created()
            raise
        self._start_heartbeat()
        return self.resumed

    def _check_overlap(self):
        work = self.path
        where = os.path.abspath(work)
        out = os.path.abspath(self.output_dir)
        if _inside(work, self.output_dir) or _inside(self.output_dir, work):
            raise UserError(
                f"The work folder\n    {where}\nand the output folder\n    {out}\n"
                f"overlap. The output folder holds only the results and their "
                f"manifest, and the work folder is deleted at the end of the run, "
                f"so the two must be separate folders. Choose, for example:\n"
                f"    --work-dir \"{out}.work\"")
        for path in self.protected_files:
            if _inside(path, work):
                raise UserError(
                    f"The work folder\n    {where}\ncontains your file\n"
                    f"    {os.path.abspath(path)}\n"
                    f"MaterIA deletes its work folder at the end of a run, so it "
                    f"will not use a folder that holds your files. Choose a new "
                    f"folder, for example:\n"
                    f"    --work-dir \"{os.path.join(where, 'materia_work')}\"")

    def _create_or_find(self):
        work = self.path
        parent = os.path.dirname(os.path.abspath(work))
        try:
            os.makedirs(parent, exist_ok=True)
            os.mkdir(work)
            self.created = True
        except FileExistsError:
            if not os.path.isdir(work):
                raise UserError(f"The work folder '{work}' is the name of an existing "
                                f"file. Choose another with --work-dir.")
        except OSError as exc:
            raise UserError(cannot_create_message(work, exc))

    def _check_contents_and_stamp(self):
        work = self.path
        stamp_path = os.path.join(work, STAMP)
        # A run stopped while it wrote its first stamp leaves a half-written copy;
        # that copy says nothing about the folder and is not counted.
        unfinished = (LOCK, PROBE, STAMP + ".tmp", STAMP_COPY + ".tmp")
        names = [n for n in os.listdir(work) if n not in unfinished]
        found = _read_stamp(stamp_path) or _read_stamp(os.path.join(work, STAMP_COPY))
        if found is None and names and README_NAME in names and all(map(is_own, names)):
            # MaterIA's folder, with both stamps damaged or deleted by hand. The
            # checkpoints vouch for themselves (each records its model and its
            # hash), so the folder is kept; only who created it is unknown, and
            # then the folder itself is kept at the end.
            found = {"stamp": self.stamp, "created_folder": False}
        if found is not None:
            found_stamp = found.get("stamp")
            if found_stamp != self.stamp:
                differs = sorted(k for k in set(self.stamp) | set(found_stamp or {})
                                 if (found_stamp or {}).get(k) != self.stamp.get(k))
                raise UserError(
                    f"The work folder\n    {os.path.abspath(work)}\n"
                    f"holds the scores of another model or other model settings"
                    + (f" (it differs in: {', '.join(differs)})" if differs else "")
                    + ".\nThey cannot be reused for this run. If no other run is "
                      "using that folder, delete it and run again; otherwise give "
                      "this run its own folder with --work-dir.")
            self.created = bool(found.get("created_folder"))
            self.resumed = True
            self._write_stamps()          # repairs a stamp edited or deleted by hand
            return
        # No stamp: whatever is here was not written by a MaterIA run (a run writes
        # its stamp before anything else). A file that merely has one of MaterIA's
        # names -- a user's own sentences.csv -- is the user's.
        foreign = names
        if foreign:
            shown = ", ".join(sorted(foreign)[:5]) + (" ..." if len(foreign) > 5 else "")
            raise UserError(
                f"The work folder\n    {os.path.abspath(work)}\n"
                f"already holds files that MaterIA did not write ({shown}).\n"
                f"MaterIA deletes its work folder at the end of a run, so it uses only "
                f"a new or empty folder. Nothing was changed. Choose a new folder, "
                f"for example:\n"
                f"    --work-dir \"{os.path.join(os.path.abspath(work), 'materia_work')}\"")
        self._write_stamps()

    def _write_stamps(self):
        record = {"stamp": self.stamp, "created_folder": self.created}
        for name in (STAMP, STAMP_COPY):
            _write_json_atomic(os.path.join(self.path, name), record)
        readme = os.path.join(self.path, README_NAME)
        try:
            with open(readme, "w", encoding="utf-8") as f:
                f.write(README_TEXT)
        except OSError:
            pass

    # ------------------------------------------------------------------ lock
    def _lock_path(self):
        return os.path.join(self.path, LOCK)

    def _acquire_lock(self):
        self._lock = RunLock(self._lock_path(), os.path.join(self.path, PROBE),
                             lambda holder: in_use_message(self.path, holder),
                             say=self.say)
        self._lock.acquire()

    def _start_heartbeat(self):
        self._lock.start_heartbeat()

    def release(self):
        """Stop the heartbeat and drop the lock, if this run holds it."""
        if self._lock is not None:
            self._lock.release()

    # --------------------------------------------------------------- cleanup
    def clean(self):
        """Delete the files this pipeline wrote. Returns the names left behind."""
        if not os.path.isdir(self.path):
            return []
        left = []
        for name in os.listdir(self.path):
            full = os.path.join(self.path, name)
            if is_own(name) and os.path.isfile(full):
                _remove(full)
            else:
                left.append(name)
        if self.created and not left:
            try:
                os.rmdir(self.path)
            except OSError:
                pass
        return left

    def _forget_if_created(self):
        """After a refusal: remove a folder this run created and left empty."""
        if self.created and os.path.isdir(self.path):
            names = [n for n in os.listdir(self.path) if is_own(n)]
            for n in names:
                _remove(os.path.join(self.path, n))
            try:
                os.rmdir(self.path)
            except OSError:
                pass


# Batch-scheduler variables that name one job. One job can run several tasks at
# once (srun with --nodes=2 or --ntasks=2), and they share the job's number, so the
# number alone does not tell a requeued instance from a live sibling task. Slurm
# also counts the requeues of a job (SLURM_RESTART_COUNT): a lock written by the
# same job at a LOWER count belongs to an instance the scheduler has stopped.
JOB_VARIABLES = ("SLURM_JOB_ID", "PBS_JOBID", "LSB_JOBID", "JOB_ID")

# How often a waiting run looks at another computer's lock.
POLL_SECONDS = 5


def _job_id():
    for name in JOB_VARIABLES:
        value = os.environ.get(name)
        if value:
            return f"{name}={value}"
    return None


def _restart_count():
    """How many times Slurm has requeued this job (0 on the first run), or None
    where the scheduler does not say."""
    if not os.environ.get("SLURM_JOB_ID"):
        return None
    try:
        return int(os.environ.get("SLURM_RESTART_COUNT") or 0)
    except ValueError:
        return None


def _process_start(pid):
    """When process `pid` started, as "<boot id>:<clock ticks since boot>", or None
    where the system does not show it. Two processes with one number never share
    this value, so it tells the run that wrote a lock from a later process that
    was given the same number."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            fields = f.read().rsplit(b")", 1)[1].split()
        ticks = fields[19].decode()              # field 22 of proc(5): starttime
        with open("/proc/sys/kernel/random/boot_id") as f:
            boot = f.read().strip()
    except (OSError, IndexError, ValueError):
        return None
    return f"{boot}:{ticks}"


class RunLock:
    """A lock file that says which run holds something, kept alive by a heartbeat.

    Whether a lock someone else holds is still alive is decided in this order:

    1. Same computer: ask the operating system whether the process still exists.
       A process that is paused (Ctrl-Z) still exists and keeps its lock, however
       long ago it last touched the file. A later process that was given the same
       number is told apart by its start time.
    2. Another computer, same Slurm job at a lower requeue count: the earlier
       instance has been stopped by the scheduler, so the lock is taken over at
       once. (Two tasks of one job share the job number and the count, so a
       sibling task is never mistaken for a requeued instance.)
    3. Otherwise: a live run touches its lock every
       HEARTBEAT_SECONDS. MaterIA waits, up to STALE_SECONDS after the last touch.
       If the lock is touched in that time, its run is alive and this run stops;
       if not, the lock is taken over.
    """

    def __init__(self, path, probe, message, say=None):
        self.path, self.probe, self.message = path, probe, message
        self.say = say or (lambda text: None)
        self.token = None
        self._stop = self._thread = None

    def acquire(self):
        mine = {"host": socket.gethostname(), "pid": os.getpid(),
                "process_start": _process_start(os.getpid()), "job": _job_id(),
                "restart": _restart_count(),
                "started": _dt.datetime.now().isoformat(timespec="seconds"),
                "token": uuid.uuid4().hex}
        for _ in range(5):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                holder = self.read()
                if holder is None:
                    continue                    # released in between: try again
                if not self._stale(holder, mine):
                    raise UserError(self._refusal(holder, mine))
                self._take_over(holder)
                continue
            except OSError as exc:
                raise UserError(lock_write_message(self.path, exc))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(mine, f)
            except OSError as exc:
                _remove(self.path)
                raise UserError(lock_write_message(self.path, exc))
            self.token = mine["token"]
            return
        raise UserError(self._refusal(self.read() or {}, mine))

    def _refusal(self, holder, mine):
        text = self.message(holder)
        if (mine["job"] and holder.get("job") == mine["job"]
                and holder.get("host") != mine["host"]):
            text += ("\nThat run belongs to this same batch job, on another node: "
                     "the job runs MaterIA more than once at the same time (for "
                     "example srun with --nodes=2 or --ntasks=2). MaterIA uses one "
                     "GPU in one task; ask for one task, e.g. #SBATCH --ntasks=1.")
        return (text + f"\nIf you are sure that no MaterIA run is working on it, "
                       f"delete the lock file\n    {os.path.abspath(self.path)}\n"
                       f"and run the command again.")

    def read(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            return {}   # being written right now, or damaged: judged by its age

    def _age(self):
        """Seconds since the lock was last touched, by the file server's clock."""
        try:
            with open(self.probe, "w") as f:
                f.write("")
            now = os.stat(self.probe).st_mtime
            os.remove(self.probe)
            return now - os.stat(self.path).st_mtime
        except OSError:
            return 0.0

    def _stale(self, holder, mine):
        same_host = holder.get("host") == mine["host"]
        if same_host and os.name != "nt" and isinstance(holder.get("pid"), int):
            # (Not on Windows, where os.kill(pid, 0) would end the process.)
            return not _process_alive(holder["pid"], holder.get("process_start"))
        if (not same_host and mine["job"] and holder.get("job") == mine["job"]
                and isinstance(mine["restart"], int)
                and isinstance(holder.get("restart"), int)
                and holder["restart"] < mine["restart"]):
            return True                         # an instance stopped before a requeue
        age = self._age()
        if age > STALE_SECONDS:
            return True
        try:
            touched = os.stat(self.path).st_mtime
        except OSError:
            return True
        wait = STALE_SECONDS - age
        self.say(f"Note: {self.message_short(holder)} Its last sign of life was "
                 f"{age:.0f} s ago; waiting up to {wait:.0f} s to see whether it is "
                 f"still running ...")
        waited = 0.0
        while waited < wait:
            step = min(POLL_SECONDS, wait - waited)
            time.sleep(step)
            waited += step
            try:
                if os.stat(self.path).st_mtime != touched:
                    return False                # touched: that run is alive
            except FileNotFoundError:
                return True                     # released while we waited
        return True

    @staticmethod
    def message_short(holder):
        return (f"Another MaterIA run (process {holder.get('pid')} on "
                f"{holder.get('host')}) holds this run's lock.")

    def _take_over(self, holder):
        """Move a stale lock aside, atomically, so only one run can take it over."""
        aside = f"{self.path}-{uuid.uuid4().hex}.materia-stale"
        try:
            os.rename(self.path, aside)
        except FileNotFoundError:
            return False
        except OSError as exc:
            # The lock is dead, but this user cannot move it: a shared folder
            # that is read-only to them, for example.
            raise UserError(lock_write_message(self.path, exc))
        try:
            with open(aside, encoding="utf-8") as f:
                moved = json.load(f)
        except (OSError, ValueError):
            moved = {}
        if holder and moved.get("token") != holder.get("token"):
            # Another run took the stale lock over in between and wrote its own:
            # put it back and let the loop judge it again.
            try:
                os.rename(aside, self.path)
            except OSError:
                pass
            return False
        try:
            _remove(aside)
        except OSError:
            pass                                # moved aside is enough
        return True

    def start_heartbeat(self):
        self._stop = threading.Event()
        path = self.path

        def beat():
            while not self._stop.wait(HEARTBEAT_SECONDS):
                try:
                    os.utime(path, None)
                except OSError:
                    pass

        self._thread = threading.Thread(target=beat, name="materia-lock", daemon=True)
        self._thread.start()

    def release(self):
        if self._stop is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._stop = None
        if self.token is not None:
            holder = self.read()
            if holder and holder.get("token") == self.token:
                _remove(self.path)
            self.token = None


def _process_alive(pid, process_start=None):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    # A process with that number exists. Where the system shows start times, it is
    # the run that wrote the lock only if it started at the same moment.
    if process_start:
        now = _process_start(pid)
        if now is not None:
            return now == process_start
    # The number may since have been given to an unrelated program. Where the
    # system shows command lines, a process that is neither Python nor MaterIA is
    # not the run that wrote the lock.
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().lower()
        return b"python" in cmd or b"materia" in cmd
    except OSError:
        return True


def _read_stamp(path):
    try:
        with open(path, encoding="utf-8") as f:
            found = json.load(f)
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) and "stamp" in found else None


def in_use_message(work, holder):
    who = (f"process {holder.get('pid')} on {holder.get('host')}, started "
           f"{holder.get('started')}") if holder.get("pid") else "another run"
    return (f"Another MaterIA run is using the work folder\n"
            f"    {os.path.abspath(work)}\n"
            f"right now ({who}). Two runs cannot share one work folder. Wait for that "
            f"run to finish, or give this one its own output name (-o) or its own "
            f"--work-dir. Do not delete the folder while that run is working.\n"
            f"If that run has stopped, run this command again: MaterIA takes the "
            f"folder over once it sees that the run has ended.")


def lock_write_message(path, exc):
    """A lock file could not be written: the folder is not writable, or full."""
    import errno
    folder = os.path.dirname(os.path.abspath(path))
    code = getattr(exc, "errno", None)
    if code in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)):
        advice = "The disk or your quota is full: free some space, or ask for more quota."
    elif code in (errno.EACCES, errno.EPERM, errno.EROFS):
        advice = ("You cannot write to that folder. Choose an output (-o) or a "
                  "--work-dir in a folder you can write to.")
    else:
        advice = "Check that you can write to that folder."
    return (f"I cannot write in the folder\n    {folder}\n"
            f"({exc.strerror or exc}). Nothing was changed.\n{advice}")


def cannot_create_message(work, exc):
    where = os.path.abspath(work)
    lines = [f"I cannot create the work folder\n    {where}\n({exc.strerror or exc}).",
             "Check that you can write to the folder above it."]
    parts = [p for p in where.split(os.sep) if p]
    if len(parts) <= 2:
        lines.append("The path is very short, which usually means it was built from "
                     "a variable that is not set, e.g. --work-dir \"$SCRATCH/materia_work\" "
                     "with $SCRATCH empty.")
    return "\n".join(lines)


def _remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _write_json_atomic(path, data):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
