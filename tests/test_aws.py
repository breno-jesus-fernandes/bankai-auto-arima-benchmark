"""Tests for CloudFormation plan generation and AWS auto-shutdown arming."""
from __future__ import annotations

from datetime import datetime, timezone
import pytest

from bankai_arima_benchmark.aws_ecs import infrastructure, task_definition
from bankai_arima_benchmark.budget import SHUTDOWN_ACTION, arm_shutdown, estimate_cost_usd


def test_infrastructure_has_zero_capacity_and_smt_disabled() -> None:
    tpl = infrastructure(
        experiment="bankai-arima-test",
        bucket="my-bench-bucket",
        subnets=["subnet-123"],
        security_groups=["sg-123"],
        instance="c7a.8xlarge",
    )
    fleet = tpl["Resources"]["Fleet"]["Properties"]
    assert fleet["DesiredCapacity"] == "0"
    assert fleet["MinSize"] == "0"
    assert fleet["MaxSize"] == "1"

    lt = tpl["Resources"]["LaunchTemplate"]["Properties"]["LaunchTemplateData"]
    assert lt["InstanceType"] == "c7a.8xlarge"
    assert lt["CpuOptions"] == {"CoreCount": 32, "ThreadsPerCore": 1}


def test_infrastructure_graviton_arm64_uses_arm_ami_and_omits_cpu_options() -> None:
    tpl = infrastructure(
        experiment="bankai-arima-arm",
        bucket="my-bench-bucket",
        subnets=["subnet-123"],
        security_groups=["sg-123"],
        instance="c7g.8xlarge",
    )
    assert "arm64" in tpl["Parameters"]["EcsAmi"]["Default"]
    lt = tpl["Resources"]["LaunchTemplate"]["Properties"]["LaunchTemplateData"]
    assert lt["InstanceType"] == "c7g.8xlarge"
    assert "CpuOptions" not in lt
    outputs = {"ExecutionRole": "arn:exec", "TaskRole": "arn:task", "Logs": "/bankai-arima/x"}
    digest = "123456789012.dkr.ecr.us-east-1.amazonaws.com/bench@sha256:" + "b" * 64
    td = task_definition(
        experiment="bankai-arima-arm",
        image=digest,
        region="us-east-1",
        outputs=outputs,
        command=["--datasets", "m3_monthly"],
        instance="c7g.8xlarge",
    )
    assert td["runtimePlatform"]["cpuArchitecture"] == "ARM64"


def test_task_definition_requires_pinned_digest() -> None:
    outputs = {"ExecutionRole": "arn:exec", "TaskRole": "arn:task", "Logs": "/bankai-arima/x"}
    with pytest.raises(ValueError):
        task_definition(
            experiment="bankai-arima-test",
            image="repo/img:latest",
            region="us-east-1",
            outputs=outputs,
            command=["--datasets", "m3_monthly"],
        )
    digest = "123456789012.dkr.ecr.us-east-1.amazonaws.com/bench@sha256:" + "a" * 64
    td = task_definition(
        experiment="bankai-arima-test",
        image=digest,
        region="us-east-1",
        outputs=outputs,
        command=["--datasets", "m3_monthly"],
        instance="c7a.4xlarge",
    )
    assert td["cpu"] == "16384"
    assert td["containerDefinitions"][0]["image"] == digest


class _FakeASG:
    def __init__(self) -> None:
        self.actions: list[dict] = []

    def describe_auto_scaling_groups(self, AutoScalingGroupNames):
        return {
            "AutoScalingGroups": [
                {
                    "AutoScalingGroupName": AutoScalingGroupNames[0],
                    "MinSize": 0,
                    "MaxSize": 1,
                    "DesiredCapacity": 0,
                    "Instances": [],
                    "SuspendedProcesses": [],
                    "NewInstancesProtectedFromScaleIn": False,
                }
            ]
        }

    def describe_scheduled_actions(self, AutoScalingGroupName, ScheduledActionNames=None):
        if ScheduledActionNames:
            return {"ScheduledUpdateGroupActions": [a for a in self.actions if a["ScheduledActionName"] in ScheduledActionNames]}
        return {"ScheduledUpdateGroupActions": list(self.actions)}

    def put_scheduled_update_group_action(self, **kwargs):
        self.actions.append(kwargs)


def test_arm_shutdown_verifies_scheduled_action() -> None:
    fake = _FakeASG()
    now = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    deadline = arm_shutdown(fake, "fleet-1", duration_seconds=7200, now=now)
    assert deadline == datetime(2026, 12, 16, 14, 0, 0, tzinfo=timezone.utc)
    assert len(fake.actions) == 1
    assert fake.actions[0]["ScheduledActionName"] == SHUTDOWN_ACTION
    assert estimate_cost_usd("c7a.4xlarge", 2) > 0
