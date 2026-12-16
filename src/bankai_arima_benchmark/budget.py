"""AWS-side auto-shutdown arming and BRL 50 hard budget ledger."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from typing import Any

from .config import INSTANCES

SHUTDOWN_ACTION = "bankai-arima-budget-shutdown"
UNIT_SECONDS = 3600
LEDGER_KEY = "bankai-arima-budget/campaign-50-brl.json"
TOTAL_BRL = Decimal("50.00")
RESERVE_BRL = Decimal("10.00")
FX_BRL_PER_USD = Decimal("6.00")
SAFETY_MULTIPLIER = Decimal("1.25")


def estimate_cost_usd(instance: str, hours: int) -> float:
    if instance not in INSTANCES:
        raise ValueError(f"Unsupported instance type: {instance!r}")
    if hours < 1:
        raise ValueError("hours must be >= 1")
    return round(float(INSTANCES[instance]["hour_usd"]) * hours, 4)


def estimate_reservation_brl(instance: str, hours: int) -> Decimal:
    usd = Decimal(str(estimate_cost_usd(instance, hours)))
    return (usd * FX_BRL_PER_USD * SAFETY_MULTIPLIER).quantize(Decimal("0.01"))


def reserve_budget(
    s3: Any,
    bucket: str,
    launch_id: str,
    instance: str,
    hours: int,
) -> dict[str, Any]:
    """Atomically reserve BRL budget in S3 before enabling any paid EC2 capacity."""
    cost_brl = estimate_reservation_brl(instance, hours)
    response = s3.get_object(Bucket=bucket, Key=LEDGER_KEY)
    with response["Body"] as body:
        ledger = json.load(body)
    total = Decimal(str(ledger["total_brl"]))
    reserve = Decimal(str(ledger["reserve_brl"]))
    launches = ledger.setdefault("launches", {})
    if launch_id in launches:
        raise RuntimeError(f"Launch {launch_id!r} already reserved in budget ledger")
    allocated = sum((Decimal(str(item["reserved_brl"])) for item in launches.values()), Decimal("0.00"))
    usable = total - reserve
    if allocated + cost_brl > usable:
        raise RuntimeError(
            f"Budget cap exceeded: allocated R${allocated} + requested R${cost_brl} > usable R${usable} "
            f"(total R${total}, protected reserve R${reserve})"
        )
    launches[launch_id] = {
        "instance": instance,
        "hours": hours,
        "reserved_brl": str(cost_brl),
        "reserved_at": datetime.now(timezone.utc).isoformat(),
    }
    s3.put_object(
        Bucket=bucket,
        Key=LEDGER_KEY,
        Body=json.dumps(ledger, indent=2).encode("utf-8"),
        ContentType="application/json",
        IfMatch=response["ETag"],
    )
    return {
        "reserved_brl": str(cost_brl),
        "allocated_brl": str(allocated + cost_brl),
        "remaining_usable_brl": str(usable - allocated - cost_brl),
        "total_brl": str(total),
    }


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
