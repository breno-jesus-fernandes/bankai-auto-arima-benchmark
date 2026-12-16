# AWS ECS/EC2 Deployment Guide

O benchmark roda em instâncias dedicadas AMD EPYC sem SMT (`ThreadsPerCore=1`), 1 tarefa ECS por host:

| Instância | Núcleos físicos | RAM | Uso recomendado |
| --- | ---: | ---: | --- |
| `c7a.4xlarge` | 16 | 32 GiB | M3 full, Tourism, M4 15k |
| `c7a.8xlarge` | 32 | 64 GiB | M4 15k / full, sweep 8/16/32 threads |
| `c7a.16xlarge` | 64 | 128 GiB | M4 full (48k séries), sweep até 64 threads |

## 1. Gerar plano CloudFormation offline (sem criar recursos pagos)

```bash
uv run bankai-arima-aws plan \
  --experiment bankai-arima-v1 \
  --bucket <seu-bucket-s3> \
  --subnets <subnet-id> \
  --security-groups <sg-id> \
  --instance c7a.8xlarge \
  --output deployment/plan.json
```

## 2. Build e push da imagem para o ECR (por digest `@sha256:...`)

```bash
docker buildx build --platform linux/amd64 \
  --build-arg VCS_REF=$(git rev-parse HEAD) \
  -t <account>.dkr.ecr.us-east-1.amazonaws.com/bankai-arima-benchmark:v1 \
  --push .
```

## 3. Executar na AWS com auto-shutdown armado

O script `scripts/run_aws.py` cria a stack com `DesiredCapacity=0`, arma uma `ScheduledUpdateGroupAction` no AutoScaling para zerar a frota após `--hours` horas (verificando a leitura de volta antes de subir qualquer instância), roda a tarefa e zera a frota no fim:

```bash
uv run python scripts/run_aws.py \
  --image <account>.dkr.ecr.us-east-1.amazonaws.com/bankai-arima-benchmark@sha256:<digest> \
  --bucket <seu-bucket-s3> \
  --subnets <subnet-id> \
  --security-groups <sg-id> \
  --instance c7a.8xlarge \
  --experiment bankai-arima-m4-15k \
  --stack bankai-arima-m4-15k \
  --datasets m3_monthly m4_monthly_15k \
  --threads 32 \
  --repeats 1 \
  --hours 3 \
  --save-series-metrics
```

Ao terminar, baixe os artefatos e remova a stack:

```bash
aws s3 sync s3://<seu-bucket-s3>/bankai-arima-m4-15k/ results/m4-15k/
uv run bankai-arima-report results/m4-15k/ --output reports/m4-15k/
aws cloudformation delete-stack --stack-name bankai-arima-m4-15k
```
