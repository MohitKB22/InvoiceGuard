#!/usr/bin/env bash
# Alternative deployment: Google Cloud Run (API-model path; no GPU).
#
#   PROJECT=my-gcp-project REGION=asia-south1 DATABASE_URL=postgresql://... ./infra/cloudrun.sh
#
# Needs a Postgres with pgvector reachable from Cloud Run (Cloud SQL for PostgreSQL supports
# the vector extension, or use Neon). Secrets come from Secret Manager.
set -euo pipefail
: "${PROJECT:?set PROJECT}" "${REGION:=asia-south1}" "${DATABASE_URL:?set DATABASE_URL}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/invoiceguard"

gcloud builds submit --project "$PROJECT" --tag "$IMAGE/erp-mock" --file infra/Dockerfile.erp .
gcloud builds submit --project "$PROJECT" --tag "$IMAGE/api" --file infra/Dockerfile .

gcloud run deploy invoiceguard-erp --project "$PROJECT" --region "$REGION" --image "$IMAGE/erp-mock" \
  --allow-unauthenticated --memory 256Mi --set-env-vars "ERP_MOCK_API_KEY=$(openssl rand -hex 16)"
ERP_URL=$(gcloud run services describe invoiceguard-erp --project "$PROJECT" --region "$REGION" --format 'value(status.url)')

gcloud run deploy invoiceguard-api --project "$PROJECT" --region "$REGION" --image "$IMAGE/api" \
  --allow-unauthenticated --memory 1Gi --cpu 1 --timeout 300 \
  --set-env-vars "APP_ENV=prod,PROCESSING_MODE=inline,ERP_BASE_URL=${ERP_URL},DATABASE_URL=${DATABASE_URL}" \
  --set-secrets "API_KEYS=invoiceguard-api-keys:latest,ANTHROPIC_API_KEY=anthropic-api-key:latest"
