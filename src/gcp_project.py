"""Explicit credentials and project fence for the Columbia cloud experiments."""

from hashlib import sha256
import json
import os
import subprocess
import shutil
from functools import lru_cache
from datetime import datetime, timedelta, timezone

ACCOUNT = "REPLACE_GCP_ACCOUNT"
PROJECT = "REPLACE_GCP_PROJECT"
PROJECT_NUMBER = "REPLACE_GCP_PROJECT_NUMBER"
BILLING_SHA256 = "REPLACE_BILLING_SHA256"
REGION = "us-central1"
BUCKET = f"{PROJECT}-e6893-{REGION}"
GCLOUD = os.environ.get("GCLOUD_BIN") or shutil.which("gcloud") or "gcloud"


def gcloud(*args, **kwargs):
    # Do not forward login links or challenge text on failure.
    kwargs.setdefault("stderr", subprocess.PIPE)
    return subprocess.check_output(
        [GCLOUD, f"--account={ACCOUNT}", f"--project={PROJECT}", "--quiet", *args],
        text=True,
        **kwargs,
    )


@lru_cache(maxsize=1)
def verify_project():
    info = json.loads(
        gcloud("billing", "projects", "describe", PROJECT, "--format=json")
    )
    billing_name = info.get("billingAccountName", "")
    if (
        info["projectId"] != PROJECT
        or info.get("billingEnabled") is not True
        or sha256(billing_name.encode()).hexdigest() != BILLING_SHA256
    ):
        raise RuntimeError("Columbia project or billing account failed verification.")
    project = json.loads(gcloud("projects", "describe", PROJECT, "--format=json"))
    if str(project["projectNumber"]) != PROJECT_NUMBER:
        raise RuntimeError("Columbia project number failed verification.")
    try:
        opened = gcloud(
            "billing",
            "accounts",
            "describe",
            billing_name.rsplit("/", 1)[-1],
            "--format=value(open)",
        )
    except subprocess.CalledProcessError:
        raise RuntimeError("Unable to confirm the billing account state.") from None
    if opened.strip().lower() != "true":
        raise RuntimeError("Columbia billing account is closed.")


def session():
    """Refresh via the Columbia CLI account without consulting application-default credentials."""
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2.credentials import Credentials

    verify_project()

    def refresh(request, scopes):
        expiry = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(minutes=5)
        return gcloud("auth", "print-access-token").strip(), expiry

    credentials = Credentials(
        token=None, refresh_handler=refresh, quota_project_id=PROJECT
    )
    return AuthorizedSession(credentials)
