# Shared settings for infra scripts.
REGION=ap-south-1
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
BUCKET="turnmodel-data-${ACCOUNT_ID}-${REGION}"
ROLE=turnmodel-ec2
HF_SECRET=hf/read-token
export AWS_DEFAULT_REGION=$REGION
