"""CloudFormation template generator and ECS task definitions for AMD EC2 benchmarks."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Any

from .config import DEFAULT_INSTANCE, INSTANCES, atomic_json

AMI_PARAMETER = "/aws/service/ecs/optimized-ami/amazon-linux-2023/recommended/image_id"
AMI_PARAMETER_ARM64 = "/aws/service/ecs/optimized-ami/amazon-linux-2023/arm64/recommended/image_id"


def _ref(name: str) -> dict[str, str]:
    return {"Ref": name}


def _attr(name: str, attribute: str) -> dict[str, list[str]]:
    return {"Fn::GetAtt": [name, attribute]}


def _sub(value: str) -> dict[str, str]:
    return {"Fn::Sub": value}


def infrastructure(
    experiment: str,
    bucket: str,
    subnets: list[str],
    security_groups: list[str],
    instance: str = DEFAULT_INSTANCE,
) -> dict[str, Any]:
    """Build an offline CloudFormation template with DesiredCapacity=0 and SMT disabled."""
    if not re.fullmatch(r"[a-z][a-z0-9-]{2,40}", experiment):
        raise ValueError("experiment must match [a-z][a-z0-9-]{2,40}")
    if instance not in INSTANCES:
        raise ValueError(f"Unsupported instance {instance!r}; expected one of {sorted(INSTANCES)}")
    spec = INSTANCES[instance]

    resources: dict[str, Any] = {}

    def resource(name: str, kind: str, **properties: Any) -> None:
        resources[name] = {"Type": f"AWS::{kind}", "Properties": properties}

    def role(name: str, service: str, policies: list[dict[str, Any]] | None = None, managed: list[str] | None = None) -> None:
        resource(
            name,
            "IAM::Role",
            AssumeRolePolicyDocument={
                "Version": "2012-10-17",
                "Statement": [
                    {
                        "Effect": "Allow",
                        "Principal": {"Service": service},
                        "Action": "sts:AssumeRole",
                    }
                ],
            },
            ManagedPolicyArns=managed or [],
            Policies=policies or [],
        )

    resource("Cluster", "ECS::Cluster", ClusterName=experiment)
    resource("Logs", "Logs::LogGroup", LogGroupName=f"/bankai-arima/{experiment}", RetentionInDays=7)
    role(
        "InstanceRole",
        "ec2.amazonaws.com",
        managed=["arn:aws:iam::aws:policy/service-role/AmazonEC2ContainerServiceforEC2Role"],
    )
    role(
        "ExecutionRole",
        "ecs-tasks.amazonaws.com",
        managed=["arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"],
    )

    prefix = f"{experiment}/"
    statements = [
        {
            "Effect": "Allow",
            "Action": ["s3:GetObject", "s3:PutObject"],
            "Resource": [f"arn:aws:s3:::{bucket}/{prefix}*"],
        },
        {
            "Effect": "Allow",
            "Action": ["s3:ListBucket"],
            "Resource": f"arn:aws:s3:::{bucket}",
            "Condition": {"StringLike": {"s3:prefix": [f"{prefix}*"]}},
        },
    ]
    role(
        "TaskRole",
        "ecs-tasks.amazonaws.com",
        policies=[
            {
                "PolicyName": "BenchmarkResultsUpload",
                "PolicyDocument": {"Version": "2012-10-17", "Statement": statements},
            }
        ],
    )

    arch = str(spec.get("arch", "X86_64")).upper()
    ami_param = AMI_PARAMETER_ARM64 if arch == "ARM64" else AMI_PARAMETER

    launch_data: dict[str, Any] = {
        "ImageId": _ref("EcsAmi"),
        "InstanceType": spec["instance_type"],
        "IamInstanceProfile": {"Arn": _attr("InstanceProfile", "Arn")},
        "SecurityGroupIds": security_groups,
        "MetadataOptions": {"HttpTokens": "required", "HttpPutResponseHopLimit": 2},
        "BlockDeviceMappings": [
            {
                "DeviceName": "/dev/xvda",
                "Ebs": {
                    "VolumeSize": 100,
                    "VolumeType": "gp3",
                    "Encrypted": True,
                    "DeleteOnTermination": True,
                },
            }
        ],
        "UserData": {"Fn::Base64": _sub("#!/bin/bash\necho ECS_CLUSTER=${Cluster} >> /etc/ecs/ecs.config\n")},
    }
    if arch != "ARM64":
        launch_data["CpuOptions"] = {
            "CoreCount": spec["physical_cores"],
            "ThreadsPerCore": spec["threads_per_core"],
        }

    resource("InstanceProfile", "IAM::InstanceProfile", Roles=[_ref("InstanceRole")])
    resource(
        "LaunchTemplate",
        "EC2::LaunchTemplate",
        LaunchTemplateData=launch_data,
    )
    resource(
        "Fleet",
        "AutoScaling::AutoScalingGroup",
        MinSize="0",
        MaxSize="1",
        DesiredCapacity="0",
        NewInstancesProtectedFromScaleIn=False,
        VPCZoneIdentifier=subnets,
        LaunchTemplate={
            "LaunchTemplateId": _ref("LaunchTemplate"),
            "Version": _attr("LaunchTemplate", "LatestVersionNumber"),
        },
        Tags=[{"Key": "Name", "Value": experiment, "PropagateAtLaunch": True}],
    )
    resource(
        "CapacityProvider",
        "ECS::CapacityProvider",
        Name=experiment,
        AutoScalingGroupProvider={
            "AutoScalingGroupArn": _ref("Fleet"),
            "ManagedScaling": {"Status": "DISABLED"},
            "ManagedTerminationProtection": "DISABLED",
            "ManagedDraining": "DISABLED",
        },
    )
    resource(
        "Association",
        "ECS::ClusterCapacityProviderAssociations",
        Cluster=_ref("Cluster"),
        CapacityProviders=[_ref("CapacityProvider")],
        DefaultCapacityProviderStrategy=[{"CapacityProvider": _ref("CapacityProvider"), "Weight": 1}],
    )

    return {
        "AWSTemplateFormatVersion": "2010-09-09",
        "Description": "Reproducible AMD EC2 benchmark host for bankai-auto-arima; DesiredCapacity remains 0 until shutdown is armed.",
        "Parameters": {
            "EcsAmi": {
                "Type": "AWS::SSM::Parameter::Value<AWS::EC2::Image::Id>",
                "Default": ami_param,
            }
        },
        "Resources": resources,
        "Outputs": {
            name: {"Value": value}
            for name, value in {
                "Cluster": _ref("Cluster"),
                "CapacityProvider": _ref("CapacityProvider"),
                "Fleet": _ref("Fleet"),
                "ExecutionRole": _attr("ExecutionRole", "Arn"),
                "TaskRole": _attr("TaskRole", "Arn"),
                "Logs": _ref("Logs"),
            }.items()
        },
    }


def task_definition(
    *,
    experiment: str,
    image: str,
    region: str,
    outputs: dict[str, str],
    command: list[str],
    instance: str = DEFAULT_INSTANCE,
) -> dict[str, Any]:
    if not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", image):
        raise ValueError("Image must be pinned by digest: repository@sha256:<64-hex>")
    spec = INSTANCES[instance]
    return {
        "family": experiment,
        "requiresCompatibilities": ["EC2"],
        "networkMode": "bridge",
        "cpu": str(spec["cpu"]),
        "memory": str(spec["memory"]),
        "executionRoleArn": outputs["ExecutionRole"],
        "taskRoleArn": outputs["TaskRole"],
        "runtimePlatform": {
            "cpuArchitecture": str(spec.get("arch", "X86_64")).upper(),
            "operatingSystemFamily": "LINUX",
        },
        "containerDefinitions": [
            {
                "name": "bankai-arima-bench",
                "image": image,
                "essential": True,
                "cpu": spec["cpu"],
                "memory": spec["memory"],
                "entryPoint": ["bankai-arima-bench"],
                "command": command,
                "environment": [
                    {"name": "AWS_REGION", "value": region},
                    {"name": "BENCHMARK_IMAGE_DIGEST", "value": image},
                ],
                "logConfiguration": {
                    "logDriver": "awslogs",
                    "options": {
                        "awslogs-group": outputs["Logs"],
                        "awslogs-region": region,
                        "awslogs-stream-prefix": "benchmark",
                    },
                },
            }
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="bankai-arima-aws", description="Generate offline AWS CloudFormation plan.")
    parser.add_argument("action", choices=("plan",))
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--subnets", nargs="+", required=True)
    parser.add_argument("--security-groups", nargs="+", required=True)
    parser.add_argument("--instance", default=DEFAULT_INSTANCE, choices=sorted(INSTANCES))
    parser.add_argument("--output", default="deployment/plan.json")
    args = parser.parse_args(argv)

    template = infrastructure(
        experiment=args.experiment,
        bucket=args.bucket,
        subnets=args.subnets,
        security_groups=args.security_groups,
        instance=args.instance,
    )
    out = atomic_json(Path(args.output), template)
    print(f"CloudFormation plan written to {out}")


if __name__ == "__main__":
    main()
