"""AWS-side auto-shutdown arming and conservative cost estimation.

A scheduled AutoScaling scale-to-zero action is always armed and read back
BEFORE any paid EC2 capacity is enabled, so expired local credentials or
crashed orchestrators cannot leave a host running indefinitely.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from .config import INSTANCES

SHUTDOWN_ACTION = "bankai-arima-budget-shutdown"
UNIT_SECONDS = 3600


def estimate_cost_usd(instance: str, hours: int) -> float:
    if instance not in INSTANCES:
        raise ValueError(f"Unsupported instance type: {instance!r}")
    if hours < 1:
        raise ValueError("hours must be >= 1")
    return round(float(INSTANCES[instance]["hour_usd"]) * hours, 4)


def arm_shutdown(
    autoscaling: Any,
    fleet: str,
    *,
    duration_seconds: int = UNIT_SECONDS,
    now: datetime | None = None,
) -> datetime:
    """Arm and verify a one-shot scale-to-zero action before enabling capacity."""
    current = now or datetime.now(timezone.utc)
    if duration_seconds < 600:
        raise ValueError("duration_seconds must be at least 600s")
    deadline = (current + timedelta(seconds=duration_seconds)).replace(microsecond=0)

    groups = autoscaling.describe_auto_scaling_groups(AutoScalingGroupNames=[fleet])["AutoScalingGroups"]
    if len(groups) != 1:
        raise RuntimeError(f"AutoScalingGroup {fleet!r} not found")
    group = groups[0]
    if (
        group["MinSize"] != 0
        or group["MaxSize"] != 1
        or group["DesiredCapacity"] != 0
        or group.get("Instances")
        or group.get("SuspendedProcesses")
        or group.get("NewInstancesProtectedFromScaleIn")
    ):
        raise RuntimeError("Fleet must be idle, unsuspended, single-instance, and unprotected before arming")

    existing = autoscaling.describe_scheduled_actions(AutoScalingGroupName=fleet)["ScheduledUpdateGroupActions"]
    if existing:
        raise RuntimeError("Fleet already has scheduled actions; refusing to overwrite deadline")

    autoscaling.put_scheduled_update_group_action(
        AutoScalingGroupName=fleet,
        ScheduledActionName=SHUTDOWN_ACTION,
        StartTime=deadline,
        MinSize=0,
        MaxSize=0,
        DesiredCapacity=0,
    )
    actions = autoscaling.describe_scheduled_actions(
        AutoScalingGroupName=fleet,
        ScheduledActionNames=[SHUTDOWN_ACTION],
    )["ScheduledUpdateGroupActions"]
    if (
        len(actions) != 1
        or any(actions[0].get(k) != 0 for k in ("MinSize", "MaxSize", "DesiredCapacity"))
        or actions[0].get("Recurrence")
    ):
        raise RuntimeError("Failed to verify armed shutdown action; capacity remains zero")
    return deadline


def stop_fleet(autoscaling: Any, fleet: str) -> None:
    """Immediately scale the AutoScalingGroup to zero."""
    autoscaling.update_auto_scaling_group(
        AutoScalingGroupName=fleet,
        MinSize=0,
        MaxSize=0,
        DesiredCapacity=0,
    )
