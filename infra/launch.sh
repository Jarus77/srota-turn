#!/usr/bin/env bash
# Launch a one-shot job on EC2: ./infra/launch.sh <job> [instance_type] [max_hours]
# Packages src/ to S3, starts an instance with the job's user data, and prints the instance id.
set -euo pipefail
cd "$(dirname "$0")/.."
source infra/config.sh
JOB=${1:?job name, e.g. download}
TYPE=${2:-m6id.4xlarge}
MAX_HOURS=${3:-12}

tar czf /tmp/turnprep.tar.gz --exclude "__pycache__" --exclude "release/assets" src infra configs pyproject.toml release/srota-turn
CODE=$(shasum -a 256 /tmp/turnprep.tar.gz | cut -c1-16)
aws s3 cp /tmp/turnprep.tar.gz "s3://$BUCKET/code/$CODE.tar.gz" --only-show-errors

case "$TYPE" in
  g*|p*) AMI_PARAM=/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-amazon-linux-2023/latest/ami-id; DISK=200 ;;
  *) AMI_PARAM=/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64; DISK=100 ;;
esac
AMI=$(aws ssm get-parameter --name "$AMI_PARAM" --query Parameter.Value --output text)
USERDATA=$(sed -e "s|__BUCKET__|$BUCKET|" -e "s|__REGION__|$REGION|" -e "s|__SECRET__|$HF_SECRET|" \
  -e "s|__JOB__|$JOB|" -e "s|__MAX_HOURS__|$MAX_HOURS|" -e "s|__CODE__|$CODE|g" infra/job_userdata.sh)

# Name tag: keep to characters EC2 tag values and the CLI shorthand accept (eval jobs carry commas).
NAME=$(printf 'turnmodel-%s' "${JOB//:/-}" | tr -c 'A-Za-z0-9._:/@-' '_' | cut -c1-200)

aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" ${SUBNET:+--subnet-id "$SUBNET"} \
  ${SPOT:+--instance-market-options MarketType=spot} \
  --iam-instance-profile Name="$ROLE" \
  --instance-initiated-shutdown-behavior terminate \
  --metadata-options HttpTokens=required \
  --block-device-mappings '[{"DeviceName":"/dev/xvda","Ebs":{"VolumeSize":'"$DISK"',"VolumeType":"gp3","Encrypted":true,"DeleteOnTermination":true}}]' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME},{Key=project,Value=turnmodel}]" \
  --user-data "$USERDATA" --query 'Instances[0].InstanceId' --output text
