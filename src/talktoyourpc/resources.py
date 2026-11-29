import asyncio
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from talktoyourpc.config import get_settings
from talktoyourpc.runlog import RunLog
from talktoyourpc.store import Store

DESKTOP = "desktop"
BROWSER_CONTROL = "browser_control"
CLIPBOARD = "clipboard"


def window(target_id: int) -> str:
    return f"window:{target_id}"


def tab(target_id: int) -> str:
    return f"tab:{target_id}"


def file(path: str) -> str:
    return f"file:{path}"


class NotOwner(RuntimeError):
    """A task asked for a window or tab that it does not own."""


class ResourceBusy(RuntimeError):
    """The resources stayed busy for longer than the wait limit."""


class LeaseLost(RuntimeError):
    """The lease expired or was revoked, so the task must stop acting and ask again."""


@dataclass
class Lease:
    id: int
    task_id: int
    resources: frozenset[str]
    expires_at: float
    revoked: bool = False


@dataclass(order=True)
class _Waiter:
    priority: int
    ticket: int
    task_id: int = field(compare=False)
    resources: frozenset[str] = field(compare=False)


class ResourceManager:
    def __init__(
        self,
        store: Store,
        run_log: RunLog | None = None,
        clock: Callable[[], float] = time.monotonic,
        lease_seconds: float | None = None,
        wait_seconds: float | None = None,
    ):
        self.store = store
        self.run_log = run_log
        self.clock = clock
        if lease_seconds is None:
            lease_seconds = get_settings().lease_seconds
        if wait_seconds is None:
            wait_seconds = get_settings().lease_wait_seconds
        self.lease_seconds = lease_seconds
        self.wait_seconds = wait_seconds
        self.focus_task: int | None = None
        self._leases: dict[int, Lease] = {}
        self._waiters: list[_Waiter] = []
        self._next_number = 1
        self._changed = asyncio.Condition()

    # Ownership

    def claim(self, task_id: int, target_id: int) -> bool:
        target = self.store.get_target(target_id)
        if target is None or target.owner_task not in (None, task_id):
            return False
        self.store.set_target_owner(target_id, task_id)
        self._log("target_claimed", task_id, target=target.label)
        return True

    def release(self, task_id: int, target_id: int):
        target = self.store.get_target(target_id)
        if target and target.owner_task == task_id:
            self.store.set_target_owner(target_id, None)
            self._log("target_released", task_id, target=target.label)

    def transfer(self, target_id: int, to_task: int):
        """Hand a window or tab to another task. Only the coordinator does this, when you
        clearly mean "use that tab for this"."""
        self.store.set_target_owner(target_id, to_task)
        self._log("target_transferred", to_task, target=self.store.get_target(target_id).label)

    async def release_everything(self, task_id: int):
        """A task closed or was cancelled: give back its windows, tabs and leases."""
        for target in self.store.targets_owned_by(task_id):
            self.release(task_id, target.id)
        for lease in [lease for lease in self._leases.values() if lease.task_id == task_id]:
            await self.release_lease(lease)

    # Leases

    async def acquire(self, task_id: int, resources: Iterable[str]) -> Lease:
        wanted = frozenset(resources)
        self._check_ownership(task_id, wanted)
        waiter = self._join_queue(task_id, wanted)
        deadline = self.clock() + self.wait_seconds
        try:
            async with self._changed:
                while not self._can_take(waiter):
                    remaining = deadline - self.clock()
                    if remaining <= 0:
                        self._log("lease_timeout", task_id, resources=sorted(wanted))
                        raise ResourceBusy(
                            f"Still busy after {self.wait_seconds}s: {sorted(wanted)}"
                        )
                    try:
                        # Wake on a release, or in time to notice a lease expiring.
                        await asyncio.wait_for(self._changed.wait(), min(remaining, 0.1))
                    except TimeoutError:
                        pass
                lease = self._grant(waiter)
        finally:
            self._waiters.remove(waiter)
        return lease

    def renew(self, lease: Lease):
        if lease.revoked or lease.id not in self._leases or self.clock() >= lease.expires_at:
            raise LeaseLost(f"Lease {lease.id} for {sorted(lease.resources)} is gone.")
        lease.expires_at = self.clock() + self.lease_seconds

    async def release_lease(self, lease: Lease):
        if self._leases.pop(lease.id, None):
            self._log("lease_released", lease.task_id, resources=sorted(lease.resources))
        async with self._changed:
            self._changed.notify_all()

    async def revoke(self, resource: str, reason: str) -> list[Lease]:
        """Take a resource back right now, for example when you touch the mouse."""
        self._drop_expired()
        taken = [lease for lease in self._leases.values() if resource in lease.resources]
        for lease in taken:
            lease.revoked = True
            del self._leases[lease.id]
            self._log("lease_revoked", lease.task_id, resource=resource, reason=reason)
        async with self._changed:
            self._changed.notify_all()
        return taken

    def holder(self, resource: str) -> Lease | None:
        self._drop_expired()
        return next((lease for lease in self._leases.values() if resource in lease.resources), None)

    # Internals

    def _check_ownership(self, task_id: int, wanted: frozenset[str]):
        for resource in wanted:
            kind, _, value = resource.partition(":")
            if kind in ("window", "tab"):
                target = self.store.get_target(int(value))
                if target is None or target.owner_task != task_id:
                    raise NotOwner(f"T{task_id} does not own {resource}.")

    def _join_queue(self, task_id: int, wanted: frozenset[str]) -> _Waiter:
        priority = 0 if task_id == self.focus_task else 1
        waiter = _Waiter(priority, self._next_number, task_id, wanted)
        self._next_number += 1
        self._waiters.append(waiter)
        return waiter

    def _can_take(self, waiter: _Waiter) -> bool:
        self._drop_expired()
        if any(self.holder(resource) for resource in waiter.resources):
            return False
        # Someone ahead in the queue who wants any of the same resources goes first. Waiters
        # wanting other resources (another tab) don't block each other.
        ahead = [other for other in self._waiters if other < waiter]
        return not any(other.resources & waiter.resources for other in ahead)

    def _grant(self, waiter: _Waiter) -> Lease:
        lease = Lease(
            id=self._next_number,
            task_id=waiter.task_id,
            resources=waiter.resources,
            expires_at=self.clock() + self.lease_seconds,
        )
        self._next_number += 1
        self._leases[lease.id] = lease
        self._log("lease_granted", waiter.task_id, resources=sorted(waiter.resources))
        return lease

    def _drop_expired(self):
        now = self.clock()
        for lease in [lease for lease in self._leases.values() if now >= lease.expires_at]:
            del self._leases[lease.id]
            self._log("lease_expired", lease.task_id, resources=sorted(lease.resources))

    def _log(self, event: str, task_id: int, **data):
        if self.run_log:
            self.run_log.write(event, f"T{task_id}", **data)
