"""Provision, reserve BRL 50 budget, arm auto-shutdown, run ECS benchmark, and scale back to zero."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import boto3
from botocore import exceptions as botocore_errors
from botocore.exceptions import ClientError

from bankai_arima_benchmark.aws_ecs import infrastructure, task_definition
from bankai_arima_benchmark.budget import arm_shutdown, estimate_cost_usd, reserve_budget, stop_fleet
from bankai_arima_benchmark.engines import ENGINE_PROFILES
from bankai_arima_benchmark.config import DEFAULT_INSTANCE, INSTANCES, METHODS, PROFILES, atomic_json

CREDENTIAL_CODES = {
    "ExpiredToken",
    "ExpiredTokenException",
    "RequestExpired",
    "InvalidClientTokenId",
    "UnrecognizedClientException",
}
CREDENTIAL_ERRORS = tuple(
    err
    for err in (
        botocore_errors.NoCredentialsError,
        botocore_errors.TokenRetrievalError,
        botocore_errors.CredentialRetrievalError,
        botocore_errors.UnauthorizedSSOTokenError,
        botocore_errors.SSOTokenLoadError,
        getattr(botocore_errors, "LoginRefreshRequired", None),
        getattr(botocore_errors, "LoginTokenLoadError", None),
    )
    if err is not None
)


def _credentials_expired(error: Exception) -> bool:
    if isinstance(error, ClientError):
        return error.response.get("Error", {}).get("Code") in CREDENTIAL_CODES
    return isinstance(error, CREDENTIAL_ERRORS)


class ResilientAws:
    """Rebuilds boto3 clients if local credentials expire while polling (AWS shutdown protects cost)."""

    def __init__(self, region: str, profile: str | None = None, wait_seconds: int = 60) -> None:
        self.region = region
        self.profile = profile
        self.wait_seconds = wait_seconds
        self.renew()

    def renew(self) -> None:
        self.session = boto3.Session(profile_name=self.profile, region_name=self.region)
        self.clients: dict[str, object] = {}

    def client(self, name: str):
        if name not in self.clients:
            self.clients[name] = self.session.client(name)
        return self.clients[name]

    def retry(self, call, deadline: datetime):
        warned = False
        while True:
            try:
                return call(self)
            except Exception as err:
                if not _credentials_expired(err) or datetime.now(timezone.utc) >= deadline:
                    raise
                if not warned:
                    print(
                        f"[{datetime.now(timezone.utc).isoformat()}] AWS credentials expired; run `aws login`. "
                        f"Retrying every {self.wait_seconds}s until {deadline.isoformat()}.",
                        flush=True,
                    )
                    warned = True
                time.sleep(self.wait_seconds)
                self.renew()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run bankai-auto-arima benchmark on AWS ECS/EC2.")
    parser.add_argument("--profile", default=None, help="AWS CLI profile name (e.g., bankai).")
    parser.add_argument("--image", required=True, help="Pinned ECR image URI: repo@sha256:<digest>")
    parser.add_argument("--bucket", required=True, help="S3 bucket for JSON/CSV artifacts and budget ledger.")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--subnets", nargs="+", required=True)
    parser.add_argument("--security-groups", nargs="+", required=True)
    parser.add_argument("--instance", default=DEFAULT_INSTANCE, choices=sorted(INSTANCES))
    parser.add_argument("--experiment", default="bankai-arima-v1")
    parser.add_argument("--stack", required=True, help="CloudFormation stack name.")
    parser.add_argument("--datasets", nargs="+", default=["m3_monthly", "m4_monthly_500"], choices=sorted(PROFILES))
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=sorted(ENGINE_PROFILES))
    parser.add_argument("--threads", nargs="+", type=int, default=None, help="Defaults to instance physical cores.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--levels", nargs="*", type=float, default=None, help="Optional prediction interval levels (e.g. 80 95).")
    parser.add_argument("--entrypoint", default=None, help="Optional container entrypoint override (e.g. bankai-arima-m5-hierarchy).")
    parser.add_argument("--max-series", type=int, default=None)
    parser.add_argument("--hours", type=int, default=1, help="Max runtime before AWS auto-shutdown.")
    parser.add_argument("--timeout-seconds", type=int, default=None, help="Per-trial timeout passed to container.")
    parser.add_argument("--save-series-metrics", action="store_true")
    parser.add_argument("--profile-stages", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--max-smape-delta", type=float, default=1.0)
    parser.add_argument("--state", default="deployment/last-run.json")
    args = parser.parse_args(argv)

    threads = args.threads or [INSTANCES[args.instance]["physical_cores"]]
    est_usd = estimate_cost_usd(args.instance, args.hours)
    print(f"Launching {args.instance} for up to {args.hours}h (estimated max on-demand cost: ~${est_usd:.2f} USD)")

    aws = ResilientAws(args.region, profile=args.profile)
    s3 = aws.client("s3")
    cf = aws.client("cloudformation")
    ecs = aws.client("ecs")
    asg = aws.client("autoscaling")

    # Atomically reserve BRL budget BEFORE creating any paid capacity
    budget_info = reserve_budget(s3, args.bucket, args.stack, args.instance, args.hours)
    print(
        f"Budget reserved: R${budget_info['reserved_brl']} "
        f"(allocated R${budget_info['allocated_brl']} / usable R${float(budget_info['total_brl']) - 10:.2f}, "
        f"remaining R${budget_info['remaining_usable_brl']})",
        flush=True,
    )

    template = infrastructure(
        experiment=args.experiment,
        bucket=args.bucket,
        subnets=args.subnets,
        security_groups=args.security_groups,
        instance=args.instance,
    )
    print(f"Creating CloudFormation stack {args.stack} ...", flush=True)
    cf.create_stack(StackName=args.stack, TemplateBody=json.dumps(template), Capabilities=["CAPABILITY_IAM"])
    cf.get_waiter("stack_create_complete").wait(StackName=args.stack, WaiterConfig={"Delay": 10, "MaxAttempts": 60})
    outputs = {item["OutputKey"]: item["OutputValue"] for item in cf.describe_stacks(StackName=args.stack)["Stacks"][0]["Outputs"]}

    deadline = arm_shutdown(asg, outputs["Fleet"], duration_seconds=args.hours * 3600)
    print(f"Auto-shutdown armed on {outputs['Fleet']} for {deadline.isoformat()}", flush=True)

    if args.entrypoint == "bankai-arima-m5-hierarchy":
        command = [
            "--threads",
            str(threads[0]),
            "--bucket",
            args.bucket,
            "--experiment",
            args.experiment,
            "--output-dir",
            "/tmp/results",
            "--cache-dir",
            "/tmp/cache",
        ]
    else:
        command = [
            "--datasets",
            *args.datasets,
            "--methods",
            *args.methods,
            "--threads",
            *map(str, threads),
            "--repeats",
            str(args.repeats),
            "--bucket",
            args.bucket,
            "--experiment",
            args.experiment,
            "--output-dir",
            "/tmp/results",
            "--cache-dir",
            "/tmp/cache",
        ]
        if args.levels is not None:
            command.extend(["--levels", *[f"{lv:g}" for lv in args.levels]])
        if args.max_series is not None:
            command.extend(["--max-series", str(args.max_series)])
        if args.timeout_seconds is not None:
            command.extend(["--timeout-seconds", str(args.timeout_seconds)])
        if args.save_series_metrics:
            command.append("--save-series-metrics")
        if args.profile_stages:
            command.append("--profile-stages")
        if args.fail_fast:
            command.extend(["--fail-fast", "--max-smape-delta", str(args.max_smape_delta)])

    td = task_definition(
        experiment=args.experiment,
        image=args.image,
        region=args.region,
        outputs=outputs,
        command=command,
        instance=args.instance,
    )
    if args.entrypoint:
        td["containerDefinitions"][0]["entryPoint"] = [args.entrypoint]
    td_arn = ecs.register_task_definition(**td)["taskDefinition"]["taskDefinitionArn"]

    state = {
        "stack": args.stack,
        "experiment": args.experiment,
        "instance": args.instance,
        "image": args.image,
        "bucket": args.bucket,
        "budget": budget_info,
        "shutdown_deadline": deadline.isoformat(),
        "outputs": outputs,
        "task_definition": td_arn,
        "command": command,
    }
    atomic_json(Path(args.state), state)

    try:
        asg.update_auto_scaling_group(AutoScalingGroupName=outputs["Fleet"], MinSize=0, MaxSize=1, DesiredCapacity=1)
        print("Waiting for EC2 host to register with ECS cluster ...", flush=True)
        while not aws.retry(
            lambda a: a.client("ecs").list_container_instances(cluster=outputs["Cluster"], status="ACTIVE")["containerInstanceArns"],
            deadline,
        ):
            time.sleep(10)

        resp = ecs.run_task(
            cluster=outputs["Cluster"],
            taskDefinition=td_arn,
            count=1,
            launchType="EC2",
            placementConstraints=[
                {"type": "distinctInstance"},
                {"type": "memberOf", "expression": f"attribute:ecs.instance-type == {args.instance}"},
            ],
        )
        if resp.get("failures"):
            raise RuntimeError(f"ECS run_task failed: {resp['failures']}")
        task_arn = resp["tasks"][0]["taskArn"]
        state["task_arn"] = task_arn
        atomic_json(Path(args.state), state)
        print(f"Task started: {task_arn}", flush=True)

        while True:
            task = aws.retry(
                lambda a: a.client("ecs").describe_tasks(cluster=outputs["Cluster"], tasks=[task_arn])["tasks"][0],
                deadline,
            )
            status = task["lastStatus"]
            print(f"[{datetime.now(timezone.utc).isoformat()}] Task status: {status}", flush=True)
            if status == "STOPPED":
                code = task["containers"][0].get("exitCode")
                reason = task.get("stoppedReason")
                print(f"Task finished with exitCode={code} ({reason})", flush=True)
                break
            time.sleep(20)
    finally:
        print(f"Scaling {outputs['Fleet']} back to 0 ...", flush=True)
        aws.retry(lambda a: stop_fleet(a.client("autoscaling"), outputs["Fleet"]), deadline)
        print(
            f"\nDone. Download results with:\n"
            f"  aws s3 sync s3://{args.bucket}/{args.experiment}/ results/{args.experiment}/ --profile {args.profile or 'default'}\n"
            f"  uv run bankai-arima-report results/{args.experiment}/ --output reports/{args.experiment}/\n"
            f"Delete stack once host terminates:\n"
            f"  aws cloudformation delete-stack --stack-name {args.stack} --profile {args.profile or 'default'}\n",
            flush=True,
        )


if __name__ == "__main__":
    main()
